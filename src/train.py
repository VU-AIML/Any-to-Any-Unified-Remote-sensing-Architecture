"""
Cross-Modal I-JEPA v2 Train — Any-to-Any
==========================================
Stage routing (see `main()` at the bottom):
    meta.stage == "ijepa"   →  Stage 1   I-JEPA self-supervised pretraining
    meta.stage == "llm"     →  Stage 2a  LLM head (Qwen3.5-4B + LoRA)
    meta.stage == "hybrid"  →  Stage 2b  Cross-modal diffusion translation
                              (SD3.5 LoRA + ChannelExpander, in hybrid_translation.py)
    (default / unknown)     →  Stage 1   I-JEPA pretraining

"""
import os, sys, logging, warnings, yaml, math, time, argparse
import numpy as np, torch, torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torch.amp import autocast, GradScaler

os.environ["CPL_LOG"] = "/dev/null"
os.environ["GDAL_PAM_ENABLED"] = "NO"
logging.getLogger("rasterio").setLevel(logging.ERROR)
warnings.filterwarnings("ignore")

from data.data import CrossModalGeoDataset, crossmodal_collate_fn
from jepa import CrossModalIJEPA, build_crossmodal_ijepa

logging.basicConfig(stream=sys.stdout, level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("ijepa-v2")


# --- Thermal management (laptop-safe) ---
_nvml_handle = None

def _init_nvml():
    global _nvml_handle
    if _nvml_handle is not None:
        return True
    try:
        import pynvml
        pynvml.nvmlInit()
        _nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        return True
    except Exception:
        return False

def get_gpu_temp():
    if _nvml_handle is None and not _init_nvml():
        return None
    try:
        import pynvml
        return pynvml.nvmlDeviceGetTemperature(_nvml_handle, pynvml.NVML_TEMPERATURE_GPU)
    except Exception:
        return None

def thermal_wait(target_temp, pause_secs=5.0):
    """Block until GPU cools below target. Returns seconds waited."""
    temp = get_gpu_temp()
    if temp is None or temp <= target_temp:
        return 0.0
    torch.cuda.synchronize()
    waited = 0.0
    while True:
        time.sleep(pause_secs)
        waited += pause_secs
        temp = get_gpu_temp()
        if temp is None or temp <= target_temp:
            break
        if waited > 300:  # safety: max 5 min wait
            logger.warning(f"  🌡️ Waited 5min, still {temp}°C — continuing anyway")
            break
    if waited > 0:
        logger.info(f"  🌡️ Cooled to {temp}°C ({waited:.0f}s wait)")
    return waited


def cosine_ema_schedule(base, final, total):
    def f(step):
        p = step / max(total, 1)
        return final - (final - base) * (math.cos(math.pi * p) + 1) / 2
    return f

def cosine_lr_schedule(opt, step, total, warmup, base_lr, min_lr=1e-6):
    lr = base_lr * step / max(warmup, 1) if step < warmup else \
        min_lr + (base_lr - min_lr) * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(total - warmup, 1)))
    for g in opt.param_groups: g["lr"] = lr
    return lr

class EvaluationMetrics:
    def __init__(self, model, device):
        self.model, self.device = model, device

    @torch.no_grad()
    def compute_all(self, loader, max_batches=8, use_amp=True):
        self.model.eval()
        pools = {m: [] for m in ["optical", "s2", "s1", "embedding"]}
        for i, batch in enumerate(loader):
            if i >= max_batches: break
            data = [x.to(self.device) for x in batch[:4]]
            with autocast("cuda", dtype=torch.bfloat16 if use_amp else torch.float32, enabled=use_amp):
                for name, d in zip(pools.keys(), data):
                    pools[name].append(self.model.encode_ema(name, d).mean(dim=1).float().cpu())
        for k in pools:
            if pools[k]: pools[k] = torch.cat(pools[k], dim=0)
            else: return {}
        results = {}
        names = list(pools.keys())
        for i in range(len(names)):
            for j in range(i+1, len(names)):
                a, b = names[i], names[j]
                results[f"{a}_vs_{b}"] = (F.normalize(pools[a], dim=-1) * F.normalize(pools[b], dim=-1)).sum(-1).mean().item()
        for name, feats in pools.items():
            results[f"{name}_std"] = feats.std(dim=0).mean().item()
            results[f"{name}_var"] = feats.var(dim=0).mean().item()
            if feats.shape[0] > 1:
                c = feats - feats.mean(0, keepdim=True)
                try:
                    _, S, _ = torch.linalg.svd(c, full_matrices=False)
                    p = S / S.sum()
                    results[f"{name}_eff_rank"] = torch.exp(-(p * torch.log(p + 1e-10)).sum()).item()
                except: pass
        try:
            from sklearn.cluster import KMeans
            from sklearn.metrics import silhouette_score
            for name in ["optical", "s2"]:
                fp = pools[name].numpy()
                if fp.shape[0] >= 16:
                    lb = KMeans(n_clusters=min(8, fp.shape[0]//4), n_init=3, max_iter=50, random_state=42).fit_predict(fp)
                    if len(set(lb)) > 1: results[f"{name}_silhouette"] = float(silhouette_score(fp, lb))
        except ImportError: pass
        return results


# ===================================================================
# NLG Metrics for Stage 2a Validation
# ===================================================================

def _compute_nlg_metrics(predictions, references):
    """
    Compute BLEU-1/2/3/4, ROUGE-L, CIDEr for pred/ref string pairs.

    Args:
        predictions: list of generated strings
        references:  list of reference strings

    Returns:
        dict with bleu1..bleu4, rouge_l, cider
    """
    if not predictions:
        return {}

    results = {}

    # --- BLEU ---
    try:
        from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
        smooth = SmoothingFunction().method1
        refs_tok = [[r.split()] for r in references]
        preds_tok = [p.split() for p in predictions]
        for n in range(1, 5):
            w = [1.0 / n] * n + [0.0] * (4 - n)
            results[f"bleu{n}"] = corpus_bleu(refs_tok, preds_tok, weights=w,
                                               smoothing_function=smooth)
    except ImportError:
        pass

    # --- ROUGE-L ---
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        rl_scores = [scorer.score(r, p)["rougeL"].fmeasure
                     for r, p in zip(references, predictions)]
        results["rouge_l"] = sum(rl_scores) / len(rl_scores)
    except ImportError:
        pass

    # --- CIDEr (simplified TF-IDF based) ---
    try:
        results["cider"] = _compute_cider(predictions, references)
    except Exception:
        pass

    return results


def _compute_cider(predictions, references, n=4):
    """
    Simplified CIDEr-D computation.
    Uses TF-IDF weighted n-gram matching.
    """
    from collections import Counter

    def _ngrams(tokens, n):
        return [tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]

    def _count_ngrams(text, max_n):
        tokens = text.lower().split()
        counts = Counter()
        for i in range(1, max_n + 1):
            counts.update(_ngrams(tokens, i))
        return counts

    # Document frequency
    doc_freq = Counter()
    ref_counts = []
    for ref in references:
        c = _count_ngrams(ref, n)
        ref_counts.append(c)
        doc_freq.update(c.keys())

    num_docs = len(references)
    scores = []
    for pred, ref_c in zip(predictions, ref_counts):
        pred_c = _count_ngrams(pred, n)
        if not pred_c or not ref_c:
            scores.append(0.0)
            continue

        # TF-IDF vectors
        all_ngrams = set(pred_c.keys()) | set(ref_c.keys())
        dot, norm_p, norm_r = 0.0, 0.0, 0.0
        for ng in all_ngrams:
            idf = max(0.0, math.log((num_docs) / (1 + doc_freq.get(ng, 0))))
            p_val = pred_c.get(ng, 0) * idf
            r_val = ref_c.get(ng, 0) * idf
            dot += p_val * r_val
            norm_p += p_val * p_val
            norm_r += r_val * r_val
        denom = math.sqrt(norm_p) * math.sqrt(norm_r)
        scores.append(dot / denom if denom > 0 else 0.0)

    return sum(scores) / max(len(scores), 1) * 10.0  # CIDEr scale


def _extract_prompt_from_training_text(training_text):
    """Extract the prompt (before <|response|>) and reference (inside <|response|>...<|/response|>)."""
    import re
    resp_start = training_text.find("<|response|>")
    resp_end = training_text.find("<|/response|>")

    if resp_start == -1:
        return training_text, ""

    prompt = training_text[:resp_start + len("<|response|>")]
    if resp_end != -1:
        reference = training_text[resp_start + len("<|response|>"):resp_end]
    else:
        reference = training_text[resp_start + len("<|response|>"):]

    # Extract question for display
    q_match = re.search(r"<\|question\|>(.*?)<\|/question\|>", training_text, re.DOTALL)
    question = q_match.group(1).strip() if q_match else prompt[:80]

    return prompt, reference.strip(), question


def _run_generation_eval(model, val_loader, tokenizer, device, amp_dt, use_bf16,
                         max_gen_batches=20, max_new_tokens=128):
    """
    Generate text for val samples and compute NLG metrics.

    Returns dict with:
        overall: {bleu1..4, rouge_l, cider}
        by_task: {task: {bleu1..4, rouge_l, cider}}
        samples: [{task, question, reference, generated}]
    """
    model.llm.eval()
    model.ijepa.eval()

    all_preds, all_refs, all_tasks = [], [], []
    samples = []

    with torch.no_grad():
        for i, vb in enumerate(val_loader):
            if i >= max_gen_batches:
                break
            thermal_wait(72, 5)  # cool before generation too

            texts = vb.get("training_texts", [])
            tasks = vb.get("tasks", [])
            if not texts:
                continue

            for j, (txt, task) in enumerate(zip(texts, tasks)):
                if j >= 2:  # max 2 per batch to save time
                    break

                try:
                    prompt, reference, question = _extract_prompt_from_training_text(txt)
                except (ValueError, TypeError):
                    continue

                if not reference:
                    continue

                # Tokenize prompt
                prompt_enc = tokenizer(
                    prompt, return_tensors="pt", max_length=384,
                    truncation=True, padding=False,
                )
                prompt_ids = prompt_enc["input_ids"].to(device)
                prompt_mask = prompt_enc["attention_mask"].to(device)

                # Single image
                img = vb["image"][j:j+1].to(device)

                with autocast("cuda", dtype=amp_dt, enabled=use_bf16):
                    gen_ids = model.generate(
                        image_data=img,
                        modality_name=vb["modality"],
                        prompt_ids=prompt_ids,
                        prompt_mask=prompt_mask,
                        max_new_tokens=max_new_tokens,
                        temperature=0.0,  # greedy for eval
                    )

                # Decode — skip prompt tokens
                gen_text = tokenizer.decode(
                    gen_ids[0][prompt_ids.shape[1]:],
                    skip_special_tokens=True,
                ).strip()

                all_preds.append(gen_text)
                all_refs.append(reference)
                all_tasks.append(task)

                if len(samples) < 6:
                    samples.append({
                        "task": task,
                        "question": question,
                        "reference": reference,
                        "generated": gen_text,
                    })

    if not all_preds:
        return {}

    # Overall metrics
    overall = _compute_nlg_metrics(all_preds, all_refs)

    # Per-task metrics
    by_task = {}
    task_set = set(all_tasks)
    for t in task_set:
        t_preds = [p for p, tk in zip(all_preds, all_tasks) if tk == t]
        t_refs = [r for r, tk in zip(all_refs, all_tasks) if tk == t]
        if t_preds:
            by_task[t] = _compute_nlg_metrics(t_preds, t_refs)

    return {"overall": overall, "by_task": by_task, "samples": samples}


# ===================================================================
# Stage 2a: LLM Head Training
# ===================================================================

def train_llm(args):
    """
    Stage 2a: Train LLM head with frozen I-JEPA encoder.

    Pipeline:
        1. Build I-JEPA (frozen) from checkpoint
        2. Build Qwen3.5-4B with 4-bit LoRA
        3. Load QA dataset
        4. Train projection + LoRA with visual prefix
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0); np.random.seed(0)
    if torch.cuda.is_available():
        torch.cuda.set_device(0); torch.backends.cudnn.benchmark = True
        logger.info(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB)")

    meta = args.get("meta", {})
    data_cfg = args["data"]
    opt_cfg = args.get("optimization", {})
    llm_cfg = args.get("llm", {})
    mask_cfg = args.get("mask", {})
    log_cfg = args.get("logging", {})

    # --- Config ---
    crop_size = data_cfg.get("crop_size", 128)
    batch_size = llm_cfg.get("batch_size", data_cfg.get("batch_size", 8))
    nw = data_cfg.get("num_workers", 4)
    patch_size = mask_cfg.get("patch_size", 16)
    s2_ch = int(meta.get("s2_channels", 12))
    use_bf16 = meta.get("use_bfloat16", True)
    hf_token = meta.get("hf_token")

    # LLM-specific config
    hf_model = llm_cfg.get("hf_model", "Qwen/Qwen3.5-4B")
    lora_rank = llm_cfg.get("lora_rank", 16)
    lora_alpha = llm_cfg.get("lora_alpha", 32)
    lora_dropout = llm_cfg.get("lora_dropout", 0.05)
    max_length = llm_cfg.get("max_length", 512)
    num_epochs = llm_cfg.get("epochs", opt_cfg.get("epochs", 20))
    base_lr = float(llm_cfg.get("lr", 2e-4))
    final_lr = float(llm_cfg.get("final_lr", 1e-6))
    warmup_ep = llm_cfg.get("warmup", 2)
    wd = float(llm_cfg.get("weight_decay", 0.01))
    accum = int(llm_cfg.get("accum_steps", 4))
    proj_dropout = float(llm_cfg.get("projection_dropout", 0.1))

    # Thermal / epoch length controls
    max_iters_per_epoch = int(llm_cfg.get("max_iters_per_epoch", 0))  # 0 = full epoch
    thermal_check_interval = int(llm_cfg.get("thermal_check_interval", 100))  # check temp every N iters
    thermal_target = float(llm_cfg.get("thermal_target", 72.0))   # target max GPU temp °C
    thermal_pause = float(llm_cfg.get("thermal_pause", 10.0))     # seconds to wait when hot

    qa_dir = llm_cfg.get("qa_dir", os.path.join(data_cfg["root_path"], "..", "captions", "qa_output"))
    image_root = data_cfg["root_path"]
    ijepa_checkpoint = meta.get("read_checkpoint")

    folder = log_cfg.get("folder", "./experiments/any-to-any")
    tag = log_cfg.get("write_tag", "ijepa_crossmodal")
    llm_tag = llm_cfg.get("write_tag", f"{tag}-llm")
    log_freq = int(log_cfg.get("log_freq", 10))
    val_interval = int(llm_cfg.get("val_interval", log_cfg.get("val_interval", 2)))

    os.makedirs(folder, exist_ok=True)

    # --- 1. Build I-JEPA model (for loading checkpoint) ---
    logger.info("Building I-JEPA model for Stage 2a...")
    build_cfg = {
        "data": {"img_size": crop_size},
        "model": {"embed_dim": 768, "encoder_depth": 12, "encoder_heads": 12,
                  "predictor_dim": meta.get("pred_emb_dim", 384),
                  "predictor_depth": meta.get("pred_depth", 6),
                  "predictor_heads": 6, "patch_size": patch_size, "pretrained": None,
                  "optical_channels": 3, "s2_channels": s2_ch, "s1_channels": 2,
                  "embedding_channels": 64, "pairs_per_batch": 2},
        "mask": {"num_target_blocks": 4,
                 "target_scale": mask_cfg.get("pred_mask_scale", [0.15, 0.2]),
                 "target_aspect_ratio": mask_cfg.get("aspect_ratio", [0.75, 1.5]),
                 "min_keep": mask_cfg.get("min_keep", 10)},
        "loss": {"smooth_l1_weight": 1.0, "cosine_weight": 2.0,
                 "variance_weight": 0.5, "covariance_weight": 0.1},
        "ema": {"start": 0.996, "end": 1.0},
    }
    ijepa_model = build_crossmodal_ijepa(build_cfg).to(device)

    # --- 2. Build LLM head ---
    from llm_head import build_llm_head

    model, tokenizer = build_llm_head(
        ijepa_model=ijepa_model,
        ijepa_checkpoint=ijepa_checkpoint,
        hf_model_name=hf_model,
        hf_token=hf_token,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        ijepa_dim=768,
        projection_dropout=proj_dropout,
        device=str(device),
    )

    # --- 3. Dataset ---
    from data.llm_dataset import LLMQADataset, llm_collate_fn

    logger.info(f"Loading QA dataset from {qa_dir}...")
    full_ds = LLMQADataset(
        qa_dir=qa_dir,
        image_root=image_root,
        tokenizer=tokenizer,
        patch_size=crop_size,
        max_length=max_length,
        s2_channels=s2_ch,
    )
    n = len(full_ds); n_val = max(1, int(0.1 * n))
    train_ds, val_ds = random_split(full_ds, [n - n_val, n_val],
                                     generator=torch.Generator().manual_seed(0))
    logger.info(f"QA samples — Total: {n}, Train: {n - n_val}, Val: {n_val}")

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=nw,
        pin_memory=True, drop_last=True, collate_fn=llm_collate_fn,
        persistent_workers=nw > 0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=nw,
        pin_memory=True, drop_last=False, collate_fn=llm_collate_fn,
        persistent_workers=nw > 0,
    )

    ipe_full = len(train_loader)
    ipe = min(ipe_full, max_iters_per_epoch) if max_iters_per_epoch > 0 else ipe_full
    total_steps = ipe * num_epochs // accum
    warmup_steps = warmup_ep * ipe // accum
    logger.info(f"Iters/ep: {ipe} (of {ipe_full} total), Accum: {accum}, Eff BS: {batch_size * accum}, Steps: {total_steps}")
    logger.info(f"Thermal: target {thermal_target}°C, check every {thermal_check_interval} iters, pause {thermal_pause}s")

    # --- 4. Optimizer (only trainable params: projection + LoRA) ---
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=base_lr, weight_decay=wd, betas=(0.9, 0.999))
    scaler = GradScaler("cuda", enabled=use_bf16)

    # --- Resume ---
    start_epoch, global_step, best_val = 0, 0, float("inf")
    llm_ckpt_path = llm_cfg.get("read_checkpoint")
    if llm_ckpt_path and os.path.exists(llm_ckpt_path):
        logger.info(f"Resuming LLM training from: {llm_ckpt_path}")
        ck = torch.load(llm_ckpt_path, map_location=device, weights_only=False)
        # Load projection weights
        proj_sd = ck.get("projection_state_dict")
        if proj_sd:
            model.projection.load_state_dict(proj_sd, strict=False)
        # Load LoRA
        lora_sd = ck.get("lora_state_dict")
        if lora_sd:
            model.llm.load_state_dict(lora_sd, strict=False)
        start_epoch = ck.get("epoch", 0)
        global_step = ck.get("global_step", 0)
        best_val = ck.get("best_val_loss", float("inf"))

    best_path = os.path.join(folder, f"{llm_tag}-best.pth.tar")
    latest_path = os.path.join(folder, f"{llm_tag}-latest.pth.tar")

    amp_dt = torch.bfloat16 if use_bf16 else torch.float32

    # --- Health Check ---
    logger.info("\n" + "=" * 60 + "\nLLM HEALTH CHECK\n" + "=" * 60)
    try:
        hc_batch = next(iter(train_loader))
        model.ijepa = model.ijepa.to(device)
        model.llm.train()

        optimizer.zero_grad(set_to_none=True)
        with autocast("cuda", dtype=amp_dt, enabled=use_bf16):
            out = model(
                image_data=hc_batch["image"].to(device),
                modality_name=hc_batch["modality"],
                input_ids=hc_batch["input_ids"].to(device),
                attention_mask=hc_batch["attention_mask"].to(device),
                labels=hc_batch["labels"].to(device),
            )
        scaler.scale(out["loss"]).backward()
        scaler.step(optimizer); scaler.update()
        optimizer.zero_grad(set_to_none=True)

        pk = torch.cuda.max_memory_allocated() / 1e9
        logger.info(f"[HC] ✓ loss={out['loss'].item():.4f} VRAM={pk:.1f}GB")
        torch.cuda.empty_cache()
        logger.info("LLM HEALTH CHECK PASSED\n" + "=" * 60)
    except Exception as e:
        logger.error(f"LLM HEALTH CHECK FAILED: {e}")
        import traceback; traceback.print_exc()
        raise

    # --- Training Loop ---
    logger.info(f"\nStage 2a Training: {num_epochs} epochs")
    logger.info(f"Model: {hf_model}, LoRA r={lora_rank} α={lora_alpha}")

    for epoch in range(start_epoch, num_epochs):
        model.llm.train()
        model.ijepa.eval()
        ep_loss, ep_n = 0.0, 0
        t0 = time.time()

        for itr, batch in enumerate(train_loader):
            # --- Epoch length cap ---
            if max_iters_per_epoch > 0 and itr >= max_iters_per_epoch:
                break

            # --- Thermal gate: check BEFORE every forward pass ---
            if thermal_check_interval > 0 and itr % thermal_check_interval == 0:
                thermal_wait(thermal_target, thermal_pause)

            if itr % accum == 0:
                optimizer.zero_grad(set_to_none=True)

            slr = global_step // accum
            lr_now = cosine_lr_schedule(optimizer, slr, total_steps, warmup_steps, base_lr, final_lr)

            with autocast("cuda", dtype=amp_dt, enabled=use_bf16):
                out = model(
                    image_data=batch["image"].to(device, non_blocking=True),
                    modality_name=batch["modality"],
                    input_ids=batch["input_ids"].to(device, non_blocking=True),
                    attention_mask=batch["attention_mask"].to(device, non_blocking=True),
                    labels=batch["labels"].to(device, non_blocking=True),
                )
                loss = out["loss"] / accum

            scaler.scale(loss).backward()

            ep_loss += out["loss"].item()
            ep_n += 1
            global_step += 1

            if (itr + 1) % accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                scaler.step(optimizer); scaler.update()

            if itr % log_freq == 0:
                gpu_t = get_gpu_temp()
                t_str = f"{gpu_t}°C" if gpu_t else "?"
                logger.info(
                    f"[E{epoch + 1}/{num_epochs} I{itr:4d}/{ipe}] "
                    f"loss={out['loss'].item():.4f} lr={lr_now:.2e} "
                    f"mod={batch['modality']} "
                    f"GPU={t_str} mem={torch.cuda.max_memory_allocated() / 1e9:.1f}GB"
                )

        ns = max(ep_n, 1)
        logger.info(f"\nEpoch {epoch + 1} | loss={ep_loss / ns:.4f} | {time.time() - t0:.0f}s")

        # --- Validation ---
        if (epoch + 1) % val_interval == 0:
            logger.info("Running LLM validation...")
            torch.cuda.empty_cache()
            model.llm.eval()

            # --- Phase 1: Loss by task ---
            task_losses = {}  # task -> [loss1, loss2, ...]
            vl_total, vn_total = 0.0, 0
            with torch.no_grad():
                for i, vb in enumerate(val_loader):
                    if i >= 50: break
                    with autocast("cuda", dtype=amp_dt, enabled=use_bf16):
                        vo = model(
                            image_data=vb["image"].to(device),
                            modality_name=vb["modality"],
                            input_ids=vb["input_ids"].to(device),
                            attention_mask=vb["attention_mask"].to(device),
                            labels=vb["labels"].to(device),
                        )
                    loss_val = vo["loss"].item()
                    vl_total += loss_val; vn_total += 1
                    for t in vb.get("tasks", []):
                        task_losses.setdefault(t, []).append(loss_val)

            val_loss = vl_total / max(vn_total, 1)

            # --- Phase 2: Generate text + compute NLG metrics ---
            nlg_results = _run_generation_eval(
                model, val_loader, tokenizer, device, amp_dt, use_bf16,
                max_gen_batches=20, max_new_tokens=128,
            )

            # --- Report ---
            logger.info(f"\n{'=' * 70}")
            logger.info(f"  VALIDATION — Epoch {epoch + 1}")
            logger.info(f"{'=' * 70}")
            logger.info(f"  Val Loss: {val_loss:.4f}  Perplexity: {math.exp(min(val_loss, 20)):.2f}")
            logger.info(f"  --- Loss by Task ---")
            for t in sorted(task_losses):
                t_avg = sum(task_losses[t]) / len(task_losses[t])
                logger.info(f"    {t:12s}: {t_avg:.4f} (n={len(task_losses[t])})")

            if nlg_results:
                logger.info(f"  --- NLG Metrics (overall) ---")
                for k in ["bleu1", "bleu2", "bleu3", "bleu4", "rouge_l", "cider"]:
                    if k in nlg_results.get("overall", {}):
                        logger.info(f"    {k:12s}: {nlg_results['overall'][k]:.4f}")
                logger.info(f"  --- NLG by Task ---")
                for t in sorted(nlg_results.get("by_task", {})):
                    tm = nlg_results["by_task"][t]
                    parts = " ".join(f"{k}={v:.3f}" for k, v in sorted(tm.items()))
                    logger.info(f"    {t:12s}: {parts}")
                if nlg_results.get("samples"):
                    logger.info(f"  --- Samples ---")
                    for s in nlg_results["samples"][:3]:
                        logger.info(f"    [{s['task']}] Q: {s['question'][:80]}")
                        logger.info(f"         GT: {s['reference'][:80]}")
                        logger.info(f"         PR: {s['generated'][:80]}")
            logger.info(f"{'=' * 70}\n")

            if val_loss < best_val:
                best_val = val_loss
                torch.save({
                    "projection_state_dict": model.projection.state_dict(),
                    "lora_state_dict": {k: v for k, v in model.llm.state_dict().items()
                                        if "lora" in k.lower()},
                    "visual_start_embed": model.visual_start_embed.data,
                    "visual_end_embed": model.visual_end_embed.data,
                    "epoch": epoch + 1,
                    "global_step": global_step,
                    "best_val_loss": best_val,
                    "config": args,
                }, best_path)
                logger.info(f"★ New best! val_loss={best_val:.4f}")

        # --- Save latest ---
        torch.save({
            "projection_state_dict": model.projection.state_dict(),
            "lora_state_dict": {k: v for k, v in model.llm.state_dict().items()
                                if "lora" in k.lower()},
            "visual_start_embed": model.visual_start_embed.data,
            "visual_end_embed": model.visual_end_embed.data,
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "epoch": epoch + 1,
            "global_step": global_step,
            "best_val_loss": best_val,
            "config": args,
        }, latest_path)
        logger.info(f"Checkpoint: {latest_path}")

    # --- Save LoRA adapter separately for easy loading ---
    adapter_path = os.path.join(folder, f"{llm_tag}-adapter")
    model.llm.save_pretrained(adapter_path)
    tokenizer.save_pretrained(adapter_path)
    logger.info(f"LoRA adapter saved: {adapter_path}")

    logger.info(f"\nSTAGE 2a COMPLETE. Best val loss: {best_val:.4f}")


# ===================================================================
# Stage 1: I-JEPA Self-Supervised Training (Original)
# ===================================================================

def train_ijepa(args):
    """args = raw YAML dict."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0); np.random.seed(0)
    if torch.cuda.is_available():
        torch.cuda.set_device(0); torch.backends.cudnn.benchmark = True
        logger.info(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB)")

    meta, data, opt, mask, log = args.get("meta",{}), args["data"], args.get("optimization",{}), args.get("mask",{}), args.get("logging",{})

    use_bf16 = meta.get("use_bfloat16", True)
    root_path = data["root_path"]
    crop_size = data.get("crop_size", 128)
    batch_size = data.get("batch_size", 64)
    nw = data.get("num_workers", 4)
    patch_size = mask.get("patch_size", 16)

    w_l1 = float(meta.get("ijepa_l1_weight", 1.0))
    w_cos = float(meta.get("ijepa_cosine_weight", 2.0))
    w_var = float(meta.get("ijepa_variance_weight", 0.5))
    w_cov = float(meta.get("ijepa_covariance_weight", 0.1))
    s2_ch = int(meta.get("s2_channels", 12))
    pairs_per_batch = int(meta.get("pairs_per_batch", 2))

    ema_range = opt.get("ema", [0.996, 1.0])
    num_epochs = opt.get("epochs", 100)
    base_lr = float(opt.get("lr", 0.00015))
    final_lr = float(opt.get("final_lr", 1e-6))
    warmup_ep = opt.get("warmup", 15)
    wd = float(opt.get("weight_decay", 0.05))
    accum = int(meta.get("accum_steps", max(1, 128 // batch_size)))

    folder = log.get("folder", "./experiments/any-to-any")
    tag = log.get("write_tag", "ijepa_crossmodal")
    log_freq = int(log.get("log_freq", 10))
    val_interval = int(log.get("val_interval", 5))

    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "config_v2.yaml"), "w") as f: yaml.dump(args, f)

    # Dataset
    logger.info(f"Loading dataset from {root_path}...")
    full_ds = CrossModalGeoDataset(root_dir=root_path, patch_size=crop_size)
    n = len(full_ds); n_val = int(0.2 * n)
    train_ds, val_ds = random_split(full_ds, [n-n_val, n_val], generator=torch.Generator().manual_seed(0))
    logger.info(f"Total: {n}, Train: {n-n_val}, Val: {n_val}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=nw,
        pin_memory=True, drop_last=True, collate_fn=crossmodal_collate_fn, persistent_workers=nw>0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=nw,
        pin_memory=True, drop_last=False, collate_fn=crossmodal_collate_fn, persistent_workers=nw>0)

    ipe = len(train_loader)
    total_steps = ipe * num_epochs // accum
    logger.info(f"Iters/ep: {ipe}, Accum: {accum}, Eff BS: {batch_size*accum}, Steps: {total_steps}")

    # Model
    build_cfg = {
        "data": {"img_size": crop_size},
        "model": {"embed_dim": 768, "encoder_depth": 12, "encoder_heads": 12,
                  "predictor_dim": meta.get("pred_emb_dim", 384),
                  "predictor_depth": meta.get("pred_depth", 6),
                  "predictor_heads": 6, "patch_size": patch_size, "pretrained": None,
                  "optical_channels": 3, "s2_channels": s2_ch, "s1_channels": 2,
                  "embedding_channels": 64, "pairs_per_batch": pairs_per_batch},
        "mask": {"num_target_blocks": 4,
                 "target_scale": mask.get("pred_mask_scale", [0.15, 0.2]),
                 "target_aspect_ratio": mask.get("aspect_ratio", [0.75, 1.5]),
                 "min_keep": mask.get("min_keep", 10)},
        "loss": {"smooth_l1_weight": w_l1, "cosine_weight": w_cos,
                 "variance_weight": w_var, "covariance_weight": w_cov},
        "ema": {"start": ema_range[0], "end": ema_range[1]},
    }
    model = build_crossmodal_ijepa(build_cfg).to(device)
    tp = sum(p.numel() for p in model.parameters())
    trp = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Params: {tp:,} total, {trp:,} trainable, pairs/batch: {pairs_per_batch}")

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                   lr=base_lr, weight_decay=wd, betas=(0.9, 0.999))
    scaler = GradScaler("cuda", enabled=use_bf16)
    ema_sched = cosine_ema_schedule(ema_range[0], ema_range[1], total_steps)
    evaluator = EvaluationMetrics(model, device)

    # Resume
    start_epoch, global_step, best_val = 0, 0, float("inf")
    ckpt_path = meta.get("read_checkpoint")
    if meta.get("load_checkpoint") and ckpt_path and os.path.exists(ckpt_path):
        logger.info(f"Loading checkpoint: {ckpt_path}")
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        sd = ck.get("model_state_dict")
        if sd:
            try: model.load_state_dict(sd, strict=False); logger.info("Loaded (strict=False)")
            except Exception as e: logger.warning(f"Load failed: {e}")
        start_epoch = ck.get("epoch", 0); global_step = ck.get("global_step", 0)
        best_val = ck.get("best_val_loss", float("inf"))

    best_path = os.path.join(folder, f"{tag}-best.pth.tar")
    latest_path = os.path.join(folder, f"{tag}-latest.pth.tar")

    # Health Check
    logger.info("\n" + "="*60 + "\nHEALTH CHECK\n" + "="*60)
    try:
        hc = next(iter(train_loader))
        hcd = [x.to(device) for x in hc[:4]]
        model.train(); optimizer.zero_grad(set_to_none=True)
        with autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = model(*hcd)
        scaler.scale(out["loss"]).backward()
        scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
        model.update_target_encoder(0.999)
        pk = torch.cuda.max_memory_allocated() / 1e9
        pairs_str = ", ".join(out.get("pairs", [f"{out['ctx_mod']}→{out['tgt_mod']}"]))
        logger.info(f"[HC] ✓ loss={out['loss'].item():.4f} l1={out['l1']:.4f} "
                    f"cos={out['cos_sim']:.4f} var={out['var_loss']:.4f} "
                    f"cov={out['cov_loss']:.4f} pairs=[{pairs_str}] VRAM={pk:.1f}GB")
        del hcd, out; torch.cuda.empty_cache()
        logger.info("HEALTH CHECK PASSED\n" + "="*60)
    except Exception as e:
        logger.error(f"HEALTH CHECK FAILED: {e}")
        import traceback; traceback.print_exc(); raise

    # Training
    warmup_steps = warmup_ep * ipe // accum
    amp_dt = torch.bfloat16 if use_bf16 else torch.float32

    logger.info(f"\nTraining {num_epochs} epochs | Loss: L1({w_l1})+Cos({w_cos})+Var({w_var})+Cov({w_cov})")
    logger.info(f"Any-to-any: {pairs_per_batch} pairs/batch, 12 directional pairs total")

    for epoch in range(start_epoch, num_epochs):
        model.train()
        ep = {k: 0. for k in ["loss","l1","cos","var","cov"]}; ep["n"] = 0
        t0 = time.time()

        for itr, batch in enumerate(train_loader):
            opt_b, s2_b, s1_b, emb_b = [x.to(device, non_blocking=True) for x in batch[:4]]
            if itr % accum == 0: optimizer.zero_grad(set_to_none=True)
            slr = global_step // accum
            lr_now = cosine_lr_schedule(optimizer, slr, total_steps, warmup_steps, base_lr, final_lr)

            with autocast("cuda", dtype=amp_dt, enabled=use_bf16):
                out = model(opt_b, s2_b, s1_b, emb_b)
                loss = out["loss"] / accum
            scaler.scale(loss).backward()

            ep["loss"] += out["loss"].item(); ep["l1"] += out["l1"]
            ep["cos"] += out["cos_sim"]; ep["var"] += out["var_loss"]
            ep["cov"] += out["cov_loss"]; ep["n"] += 1
            global_step += 1

            if (itr+1) % accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                scaler.step(optimizer); scaler.update()
                model.update_target_encoder(momentum=ema_sched(slr))

            if itr % log_freq == 0:
                pairs_str = ", ".join(out.get("pairs", [f"{out['ctx_mod']}→{out['tgt_mod']}"]))
                logger.info(
                    f"[E{epoch+1}/{num_epochs} I{itr:4d}/{ipe}] "
                    f"loss={out['loss'].item():.4f} l1={out['l1']:.4f} "
                    f"cos={out['cos_sim']:.4f} var={out['var_loss']:.4f} "
                    f"cov={out['cov_loss']:.4f} lr={lr_now:.2e} "
                    f"[{pairs_str}] mem={torch.cuda.max_memory_allocated()/1e9:.1f}GB")

        ns = max(ep["n"], 1)
        logger.info(f"\nEpoch {epoch+1} | loss={ep['loss']/ns:.4f} l1={ep['l1']/ns:.4f} "
                    f"cos={ep['cos']/ns:.4f} var={ep['var']/ns:.4f} cov={ep['cov']/ns:.4f} "
                    f"| {time.time()-t0:.0f}s")

        if (epoch+1) % val_interval == 0:
            logger.info("Running validation...")
            torch.cuda.empty_cache(); model.eval()
            vl, vc, vn = 0., 0., 0
            with torch.no_grad():
                for i, vb in enumerate(val_loader):
                    if i >= 100: break
                    vd = [x.to(device) for x in vb[:4]]
                    with autocast("cuda", dtype=amp_dt, enabled=use_bf16):
                        vo = model(*vd)
                    vl += vo["loss"].item(); vc += vo["cos_sim"]; vn += 1
            val_loss = vl/max(vn,1); val_cos = vc/max(vn,1)
            er = evaluator.compute_all(val_loader, max_batches=8, use_amp=use_bf16)

            logger.info(f"\n{'='*60}\nVALIDATION — Epoch {epoch+1}\n{'='*60}")
            logger.info(f"  Val Loss: {val_loss:.4f}  Val Cos: {val_cos:.4f}")
            for k, v in sorted(er.items()):
                if "_vs_" in k: logger.info(f"    {k}: {v:.4f}")
            logger.info("  --- Collapse ---")
            for k, v in sorted(er.items()):
                if any(s in k for s in ["_std","_var","_eff_rank"]): logger.info(f"    {k}: {v:.4f}")
            logger.info("  --- Clustering ---")
            for k, v in sorted(er.items()):
                if "silhouette" in k: logger.info(f"    {k}: {v:.4f}")
            logger.info(f"{'='*60}\n")

            if val_loss < best_val:
                best_val = val_loss
                torch.save({"model_state_dict": model.state_dict(), "epoch": epoch+1,
                    "global_step": global_step, "best_val_loss": best_val, "config": args}, best_path)
                logger.info(f"★ New best! val_loss={best_val:.4f}")

        torch.save({"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(), "epoch": epoch+1, "global_step": global_step,
            "best_val_loss": best_val, "config": args}, latest_path)
        logger.info(f"Checkpoint: {latest_path}")

    logger.info(f"\nCOMPLETE. Best: {best_val:.4f}")


# ===================================================================
# Router
# ===================================================================

def main(args):
    """
    Route to the correct training stage based on `meta.stage` in the config.

    Supported stages:
        - "ijepa":  Stage 1, self-supervised cross-modal I-JEPA pretraining.
                    Trains the shared backbone + modality-specific stems on
                    paired modality data. This is the foundation that all
                    later stages reuse as a frozen encoder.
        - "llm":    Stage 2a, language head training. Plugs a frozen I-JEPA
                    encoder into a Qwen3.5-4B (4-bit + LoRA) decoder to learn
                    VQA / caption / translate-route / chat tasks.
        - "hybrid": Stage 2b, cross-modal image translation. The unified
                    diffusion path: frozen I-JEPA → embedding head → adapter
                    → SD3.5 (LoRA) → ChannelExpander[tgt_mod]. Trains on
                    paired modality data with caption embeddings.

    Anything else (or missing) falls back to "ijepa".
    """
    stage = args.get("meta", {}).get("stage", "ijepa")
    logger.info(f"Stage: {stage}")

    if stage == "llm":
        train_llm(args)
    elif stage == "hybrid":
        from hybrid_translation import main as hybrid_main
        hybrid_main(args)
    elif stage == "ijepa":
        train_ijepa(args)
    else:
        logger.warning(
            f"Unknown stage '{stage}' (expected one of: ijepa, llm, hybrid). "
            "Falling back to ijepa.")
        train_ijepa(args)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fname", type=str, default="config.yaml")
    a = p.parse_args()
    with open(a.fname) as f: cfg = yaml.safe_load(f)
    main(args=cfg)
import json, math, re, glob
from pathlib import Path
import matplotlib.pyplot as plt

ROOT = Path("output/tinyllama_like")
state_path = ROOT / "trainer_state.json"

# اگر فایل در ریشه نبود، داخل آخرین checkpoint دنبالش بگرد
if not state_path.exists():
    ckpts = sorted(
        (Path(p) for p in glob.glob(str(ROOT / "checkpoint-*")) if Path(p).is_dir()),
        key=lambda p: int(re.search(r"checkpoint-(\d+)", p.name).group(1)) if re.search(r"checkpoint-(\d+)", p.name) else -1
    )
    if not ckpts:
        raise FileNotFoundError("هیچ checkpoint-* پیدا نشد. مطمئن شو مسیر خروجی درست باشه.")
    state_path = ckpts[-1] / "trainer_state.json"
    if not state_path.exists():
        raise FileNotFoundError(f"trainer_state.json داخل {ckpts[-1]} هم پیدا نشد.")

print(f"[info] reading logs from: {state_path}")
state = json.loads(state_path.read_text(encoding="utf-8"))
logs = state.get("log_history", [])

steps, losses = [], []
eval_steps, eval_losses = [], []

s = 0
for item in logs:
    # event های مختلف ممکنه باشند؛ فقط وقتی loss هست گام را زیاد کن
    if "loss" in item:
        s += 1
        steps.append(s)
        losses.append(item["loss"])
    if "eval_loss" in item:
        eval_steps.append(s)
        eval_losses.append(item["eval_loss"])

plt.figure()
plt.plot(steps, losses, label="train_loss")
if eval_losses:
    plt.plot(eval_steps, eval_losses, label="eval_loss")
plt.xlabel("step")
plt.ylabel("loss")
plt.legend()
plt.title("Training / Eval Loss (TinyLlama-like)")
plt.tight_layout()
plt.savefig("loss_curve.png")
print("saved: loss_curve.png")

if eval_losses:
    try:
        ppl = math.exp(eval_losses[-1])
        print("final perplexity:", ppl)
    except Exception:
        pass
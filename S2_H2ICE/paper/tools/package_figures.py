"""Build the submission figure package: paper/submission/Fig1 … Fig10 (PDF + 600 dpi PNG)
from the pipeline figure files, following the mapping in 07_tables_figures.md.
Fig. 5 is a two-panel figure: (a) training profile, (b) low-idle profile, combined here
with panel labels."""
import os, shutil, re
from PIL import Image, ImageDraw, ImageFont

S = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FIG = os.path.join(S, "figures"); OUT = os.path.join(S, "paper", "submission")
os.makedirs(OUT, exist_ok=True)
MAP = {1: "F0_framework", 2: "F0b_block_diagram", 3: "F3_response_test_lowidle", 4: "F1_convergence_PID",
       5: "F5_bode_nyquist", 6: "F11_nominal_vs_robust", 7: ("F4_montecarlo_train_paper", "F4_montecarlo_test_lowidle_paper"),
       8: "F6_pareto_PID2F", 9: "F12_morris_mustar", 10: "F8_sensitivity_k_e"}

def label(im, txt):
    im = im.convert("RGB"); d = ImageDraw.Draw(im)
    try:
        f = ImageFont.truetype("arialbd.ttf", max(40, im.height // 28))
    except Exception:
        f = ImageFont.load_default()
    d.text((im.width * 0.012, im.height * 0.01), txt, fill="black", font=f)
    return im

for n, src in MAP.items():
    if isinstance(src, tuple):
        ims = [label(Image.open(os.path.join(FIG, s + ".png")), t) for s, t in zip(src, ("(a)", "(b)"))]
        w = max(i.width for i in ims); h = sum(i.height for i in ims)
        canvas = Image.new("RGB", (w, h), "white"); y = 0
        for i in ims:
            canvas.paste(i, (0, y)); y += i.height
        canvas.save(os.path.join(OUT, f"Fig{n}.png"), dpi=(600, 600))
        canvas.save(os.path.join(OUT, f"Fig{n}.pdf"), resolution=600)
        for s, t in zip(src, ("a", "b")):
            shutil.copy(os.path.join(FIG, s + ".pdf"), os.path.join(OUT, f"Fig{n}{t}_vector.pdf"))
    else:
        for ext in ("pdf", "png"):
            shutil.copy(os.path.join(FIG, f"{src}.{ext}"), os.path.join(OUT, f"Fig{n}.{ext}"))
# graphical abstract
for ext in ("pdf", "png", "svg"):
    shutil.copy(os.path.join(S, "paper", f"graphical_abstract.{ext}"), os.path.join(OUT, f"GraphicalAbstract.{ext}"))
# caption list from 07
t = open(os.path.join(S, "paper", "07_tables_figures.md"), encoding="utf-8").read()
rows = re.findall(r"^\| (Fig\. \d+) \| (.*?) \| (.*?) \|$", t, flags=re.M)
with open(os.path.join(OUT, "figure_captions.md"), "w", encoding="utf-8") as f:
    f.write("# Figure captions (submission package)\n\n")
    for n, cap, src in rows:
        f.write(f"**{n}.** {cap}  \n*Source file(s):* {src}\n\n")
print("package:", sorted(os.listdir(OUT)))

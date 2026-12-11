# CopyWrite AI

Give it your notes as text and a photo of a few lines of your handwriting (or pick a sample handwriting). It writes the notes onto ruled, plain, grid or photographed pages **in that handwriting**, then exports PNG + PDF.

- **AI models:** [Eruku](https://huggingface.co/blowing-up-groundhogs/eruku) (WACV 2026) is the GPU default. [Emuru](https://huggingface.co/blowing-up-groundhogs/emuru) remains selectable for comparison.
- **Verification:** Best mode tries whole lines when OCR is available. Failed lines fall back to short pieces. The app lists lines that need review and reports when it substituted a font.
- **Sample handwritings:** 36 real writers from the [IAM database](https://huggingface.co/datasets/Teklia/IAM-line), so you can try it without photographing your own.
- **Handwriting OCR:** [TrOCR](https://huggingface.co/microsoft/trocr-base-handwritten) reads your sample automatically (you only fix its mistakes) and checks the generated text.
- **Notebook layout:** list numbers in the margin, underlined headings, variable word gaps, and measured line reflow.
- **Baseline for comparison:** a jittered handwriting font (no AI).
- **Optional** invisible watermark.

Full design: [`docs/DESIGN.md`](docs/DESIGN.md)

## How to run it

### Run the website on Windows with an NVIDIA GPU

Run from the project folder with [uv](https://docs.astral.sh/uv/getting-started/installation/) and an up-to-date NVIDIA driver:

```powershell
uv venv --python 3.11
uv pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision
uv pip install -r requirements.txt -r requirements-model.txt
.\.venv\Scripts\python.exe app.py --backend eruku --open-browser
```

The app opens at [localhost:7860](http://127.0.0.1:7860). Choose a handwriting sample, paste text, and click **Write my notes**. Eruku and TrOCR download their weights on first use. Select **Eruku → Best** for whole-line generation and OCR-guided retries, or choose Emuru in **More options** for comparison.

If weight downloads stall on Windows, run `$env:HF_HUB_DISABLE_XET = '1'` before starting the app to use the Hub's HTTPS downloader.

### Option A: Google Colab with a T4

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CYCLOWEEB/natural-writting/blob/main/notebooks/run_on_colab.ipynb)

1. Click **Open in Colab**, or upload [the notebook file](notebooks/run_on_colab.ipynb) in Colab. For a local source bundle, upload `CopyWrite-AI-Colab.zip` using Colab's Files panel before running step 2.
2. Select **Runtime → Change runtime type → T4 GPU → Save**. Run steps 1–3. Step 1 shows the allocated GPU and step 2 clones or updates the source.
3. On a runtime that permits primary web UI use and Gradio sharing, run step 4 and open its temporary `gradio.live` link in a new browser tab. Anyone with the link can use the website while it is running. Step 5 shows the app log if needed.
4. On free Colab, set `RUN_WEB_UI = False`, edit `NOTES`, and run step 4. Download `outputs/colab/notes.pdf` in the Files panel. The first run downloads Eruku and TrOCR. [Colab usage limits](https://research.google.com/colaboratory/faq.html#restrictions)

After pushing notebook changes, reopen **Open in Colab** from GitHub to load the updated notebook. Step 2 updates the code in an existing runtime. Set `REPO_URL` in step 2 if your fork uses a different name.

### Option B: Kaggle (when Colab says it can't connect to a GPU)
Colab's free GPU has a daily limit. Kaggle gives 30 free GPU hours per week:
1. On kaggle.com: **Create → New Notebook → File → Import Notebook**, and import `notebooks/run_on_colab.ipynb` from this repo. Paste its GitHub URL, or download and upload the file.
2. In the right panel, **Session options**: set **Accelerator: GPU T4 x2** and **Internet: on**. Kaggle asks for phone verification once.
3. Run steps 1–3, then set `RUN_WEB_UI = False` and run step 4. Download the PDF from the notebook output folder.

### Option C: your laptop (no GPU; shows a plain font instead of the AI model)
Good for trying the interface and working on the layout. The AI model is switched off automatically when there is no GPU.
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python app.py --open-browser
```
`python serve.py` does the same, but also gives you a public link to share.

### Why the link is a Cloudflare tunnel, not gradio.live
Gradio's own share link goes through a relay that often answers **504 Gateway Time-out** even when the app is running fine. `serve.py`:
1. starts the app in the background
2. checks that it really answers, and prints the error if it crashed
3. opens a free [Cloudflare quick tunnel](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/do-more-with-tunnels/trycloudflare/) (no account needed)
4. prints the link only once it actually loads

Other commands:
- `python serve.py --status` shows the logs.
- `python serve.py --stop` stops the app.
- `python serve.py --gradio-share` also tries gradio.live.

## Using the app

1. **Choose a handwriting**
   - **Sample handwritings** tab: 36 real handwritings from the IAM database. Click one; the highlighted one is used. No photo or typing needed.
   - **My own handwriting** tab: upload a photo of 2-5 lines of your writing, click **Read my handwriting**, and fix any wrong words in the text box. The text must match your writing exactly.
2. **What should it write?** Paste notes or upload a `.txt` / `.docx`. Use `# Title` for an underlined heading. Use `1. Heading: Body text` for a margin number and an underlined section heading, or `1. Body text` for a numbered item. Word headings and decimal lists carry over from `.docx`.
3. **Page:** choose ruled / plain / grid paper (or a photo of a real page), the ink colour, the **Pen thickness** (0 = fine pen, 1 = ballpoint, 2 = gel pen), the handwriting size and the **Quality**:
   - **Fast:** one attempt per piece, and only pieces that fail the check are rewritten.
   - **Best:** tries whole lines first when OCR is available, then uses several short-piece attempts for difficult text.

   **More options** has page size, line spacing, margin, messiness, engine, seed and **Save debug images**.
4. Click **Write my notes**. The pages appear on the right; **Download PDF** is below them. The message above the pages says how many pieces were rewritten and whether any never passed the check.

Tips:
- If the writing is too big or small for the lines, change **Handwriting size**.
- Different samples write at different widths and some are easier for the model, so try a few.
- First generation downloads and loads models. Render times vary with the engine, text length, and quality setting.

**If the output looks wrong:** tick **More options → Save debug images**, generate again, and download the zip. It contains:
- the style line used
- every piece and every attempt, marked `ok` or `bad`
- each stitched line and the final pages
- `pieces.csv`: what the OCR read, the error rate and the width check for every piece

Send the zip along with the **Run details** text.

### Command line
```bash
python -m copywrite.cli --text samples/text/sample_notes.txt \
  --style samples/style/me.jpg \
  --backend eruku --background ruled --ink blue --quality best --debug-dir outputs/run1/debug --out outputs/run1
```
Without `--style-text`, OCR reads your sample and prints what it read. Save a corrected copy and pass it with `--style-text me.txt` if needed. Add `--watermark` for the optional watermark (needs `pip install invisible-watermark`).

## How to take a good style photo
- 2-5 lines of your normal writing, 4-8 words each, in the pen you want to imitate.
- Shoot from directly above in even light.
- Click **"Read my handwriting"**: the lines are detected and read by OCR. Fix any wrong words in the text box (flagged lines first). The text must match your writing exactly.

## Evaluation
```bash
pip install -r requirements-model.txt -r requirements-extra.txt
python scripts/evaluate.py --photos me_12lines.jpg --text me_12lines.txt --k 2 --backends eruku emuru font --out outputs/eval_me
```
This writes per-line OCR CER (TrOCR), KID/FID vs. your real lines, seconds per line, and `comparison_sheet.png` (real vs. AI vs. font).

To compare production PDFs for the same input, pass `--document notes.txt --backends eruku emuru --quality best` to the evaluator. It saves both PDFs and records timings, OCR coverage, and review locations in `summary.json`. Inspect the pages side by side for spacing and style, and compare uncertain text against the source.

## Project structure
```
app.py                      Gradio web UI
serve.py                    launcher: starts the app, checks it, opens a Cloudflare public link
copywrite/
  preprocess.py             photo -> clean 64px style lines
  ocr.py                    TrOCR: reads your sample (+ confidence) and checks generated text
  library.py                sample handwritings (IAM lines, downloaded + cached on first use)
  backends.py               EmuruGenerator (AI) / FontGenerator (baseline): one model call
  writer.py                 LineWriter: pieces -> batched generation -> OCR check -> retries -> stitch
  metrics.py                CER / letter-level CER
  background.py             page templates, ruled-line + margin detection
  layout.py                 wrapping, placement, jitter, ink compositing
  pipeline.py               end-to-end orchestration
  watermark.py              optional invisible watermark
  cli.py                    command line
scripts/evaluate.py         metrics + comparison sheet
notebooks/run_on_colab.ipynb
docs/DESIGN.md              system design document
samples/                    example text; put your handwriting photos in samples/style (git-ignored)
```

## Credits
Emuru by Pippi, Quattrini, Cascianelli, Tonioni and Cucchiara (AImageLab, CVPR 2025, MIT license). TrOCR by Microsoft (MIT). Sample handwritings from the IAM Handwriting Database (Marti & Bunke, 2002) via `Teklia/IAM-line`; downloaded at runtime, not redistributed here.

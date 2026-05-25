# Record Scroll Extractor

Reads data from your screen (Excel, Sheets, tables), filters by your question, move mouse around the desired information, scrolls automatically, and saves **results.json** + **annotated** screenshots.

---

## Install (once)

Open terminal in this folder and run:

```bash
pip install pyautogui pillow colorama google-genai rapidocr-onnxruntime numpy
```

Mac users can use `pip3` and `python3` if needed.

---

## Run

### Windows

```powershell
cd path\to\this\folder
python d.py
```

If that fails: `py d.py`

### Mac

```bash
cd path/to/this/folder
python3 d.py
```

**First time on Mac:** allow **Screen Recording** for Terminal when asked  
(System Settings → Privacy & Security → Screen Recording).

---

## When the script starts

1. **Paste your Gemini API key** when asked (get one from [Google AI Studio](https://aistudio.google.com/apikey)).
2. **Dedupe (y/n)** — `y` recommended (skips rows already saved on recent scrolls).
3. **What do you want?** — e.g. `get all records where region is central`
4. You get **5 seconds** — click the browser window with your sheet.
5. Keep the **terminal on the side** so it does not cover the data.

Press **Ctrl+C** to stop anytime.

---

## Output

| File | What |
|------|------|
| `results.json` | Extracted rows |
| `annotated/` | Screenshots with red boxes |

---

## Tips

- Open the sheet in the browser before running.
- Do not cover the sheet with the terminal.


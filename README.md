# Campus Document Assistant (on-device)
Ask questions about one PDF. Answers come with page numbers and the passages used. No cloud model or API key.

## Run it
Needs Python 3.10+ and [Ollama](https://ollama.com). Internet is needed only for setup.

    ollama pull llama3.2:3b
    ollama pull nomic-embed-text
    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    streamlit run app.py

Put the PDF at `data/document.pdf`, or upload it in the app.

## Measure it
1. Fill in `questions.csv` (10 easy, 10 hard, 5 not in the document).
2. `python evaluate.py run --mode vector` then `python evaluate.py run --mode hybrid`
3. Mark `correct` and `made_up` with 1 or 0 in both result files (save as CSV).
4. `python evaluate.py score results_vector.csv results_hybrid.csv`

## Results (fill after running)
| Setup | Accuracy | Avg time | Peak memory | Made up (of 25) |
|---|---|---|---|---|
| Before: vector search | | | | |
| After: vector + keyword search | | | | |

The app uses the "after" setup. If it scores worse, change `"hybrid"` to `"vector"` in `app.py`.

## Three worst failures
| Question | What went wrong | Next fix |
|---|---|---|
| | | |
| | | |
| | | |

## Limits
Scanned PDFs are not supported. Tables may be read in the wrong order. Memory is Ollama's loaded models plus the Python process.
"# campus-assistant" 
"# campus-assistant-local" 
"# campus-assistant-local" 

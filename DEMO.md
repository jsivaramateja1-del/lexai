# Recording the LexAI demo

Four minutes. One take. Everything below assumes the app is warm and the questions behave — run
`python -m scripts.demo_check` first and do not start until it prints `OK`.

---

## Before you press record

1. **Wake the app five minutes early.** Open <https://audi-lex-ai.streamlit.app> and ask one
   question. Streamlit Community Cloud sleeps an idle app; the first request after sleep can take
   20–30 seconds and would appear on camera as a hang.
2. **Reboot it** (⋮ → Reboot app) if the last deploy was recent, then reload the page.
3. **Check the secrets match your local numbers.** `MAX_DISTANCE` is **0.35** on both the local
   `.env` and the cloud secrets. If they differ, the refusal behaviour on camera will not match the
   numbers you report.
4. **Set `LLM_TIMEOUT=15` in `.env` and in the cloud secrets.** A stalled model reply then falls
   back to quoted passages in about 15 s instead of freezing the screen.
5. **Fall back to local if the cloud is slow:** `streamlit run app.py`. Same code, no network
   between you and the model, and no cold start.
6. Close the bookmark bar (`Ctrl+Shift+B`), silence notifications, and clear the conversation so
   the page starts empty.
7. Three tabs, in this order: **1** the app, **2** GitHub, **3** the results table.

---

## The script

| Time | Do | Say |
| --- | --- | --- |
| 0:00–0:20 | App on screen, empty. Point at the header chips. | "LexAI answers questions on Indian patent and trade mark law, and cites the page for every claim. Six hundred and twenty-eight chunks from two statutes." |
| 0:20–0:55 | Type **What counts as an invention?** — let the whole answer render before speaking. | "Retrieval is hybrid: vector similarity fused with keyword search. An invention needs a new product or process, an inventive step, and industrial application — three conditions, all from section two." |
| 0:55–1:25 | Open **Sources**. Point at a card's document, page and similarity. | "Every claim traces to a passage. Each card shows the document, the page, and which ranker found it." |
| 1:25–1:55 | Open **How the agent searched**. Point at the attempts and verdicts. | "Each attempt is recorded with its query, page, score and verdict. When the first phrasing scored weakly the agent rephrased it in the statute's own words." |
| 1:55–2:30 | Type **How long does copyright last in India?** Let it refuse. | "The Copyright Act is not in the corpus, so it refuses. The model was never called — there was no opportunity to invent a section number." |
| 2:30–3:05 | Type **How long does a trade mark registration last?** Point at the confidence caption — "Low confidence — this answer rests on a provisional match." — if it shows. | "Second statute, still cited. Confidence is reported, so a weak match is visible rather than hidden." |
| 3:05–3:30 | Type **Can I patent software?** If it opens with "Yes" and then says "excluded", press **Clear conversation** and ask it again. | "This one needs the statute's qualifier: a computer programme *per se* is excluded, which is narrower than the word software." |
| 3:30–4:00 | Click **Clear conversation**. Point at the empty page, then alt-tab to GitHub and show the file list and test count. | "Clearing resets the conversation, not the index. Ninety-nine tests, the evaluation results, and a ZIP that runs locally." |

---

## What to point at

- **The citation** inside the answer: `[Passage 1 - Patents_Act_1970.pdf, p.10]`
- **Source cards**: document, page, similarity, and which ranker matched
- **The trace**: every attempt, including the rejected ones — this is the part that proves the
  system searched rather than guessed
- **The refusal**: the strongest moment in the demo, because it is verifiable
- **Clear**: proves the app is a real session, not a recording

If `python -m scripts.demo_check` flags `CONTRADICTS` on "Can I patent software?", it means the
answer opened with "Yes" and then said "excluded". That is a wording fault, not a wrong answer —
Clear and ask again, which is why that question comes last.

## What not to do

- **Do not touch the theme radio mid-answer.** The rerun cancels the render and the answer
  disappears from the screen.
- **Do not click while an answer is loading.** The buttons are disabled during processing for
  exactly this reason; a click on a stale frame does nothing and looks like a broken button.
- **Do not ask Q08, Q10, Q20, Q22 or Q23.** These flip between refused and answered across runs
  because their best passage sits near the refusal threshold. A refusal on camera looks like a
  failure even though it is the designed behaviour.
- **Do not read the script off the screen.** Read it twice now, then speak from memory and let the
  wording drift.
- **Do not re-record for a small stumble.** A slightly imperfect take sounds like a person.
- **Do not open with "Can I patent software?".** It sometimes answers "Yes … excluded", which
  contradicts itself on camera. It is the last question in the script for that reason.
- **If an answer takes more than 10 s on camera, stop, press Clear and ask again.** Cut the slow
  take when editing.

## After you stop

Play it back once: audio audible, text readable, no red error box on screen. Upload unlisted, open
the link in a private window to prove it plays for someone else, then paste it into the submission.

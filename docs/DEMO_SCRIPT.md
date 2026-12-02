# Demo video — shot-by-shot script

Target: **2 min 40 s**, screen recording with voice-over. Record at 1920×1080 so the UI text stays
legible. Do a silent dry run first; a demo that stutters costs more than one that is shorter.

**Before you hit record**
- Terminal 1: `.venv\Scripts\activate`, then `streamlit run app.py` — let it load fully.
- Terminal 2: `python -m scripts.ingest --reset` already done, so the sidebar reads 629 chunks.
- Close every other window, notification and tab. Hide bookmarks.
- Have the fallback ready: the five screenshots in a folder, in case the network dies mid-take.

---

## Shot 1 · 0:00–0:12 · The problem

**On screen:** the landing page, scrolled to the hero.
**Say:** "Indian patent and trademark law is public and free, and almost nobody reads it — it's 120
pages of cross-referenced statute. So people ask a chatbot instead. And a chatbot answers instantly,
confidently, and sometimes invents a section number."

## Shot 2 · 0:12–0:22 · The rule

**On screen:** cut to the Streamlit app, header and status chips visible.
**Say:** "LexAI has one rule: it cannot answer from memory. It has to find the passages first, and
show me the page. If the documents don't cover the question, it says so."

## Shot 3 · 0:22–0:55 · A question it answers

**On screen:** type `can I patent software`, press enter, let the answer appear.
**Say:** "Here's a real question. It searched the Act, and the first phrasing wasn't good enough, so
it rephrased in the statute's own words — computer programme per se — and found Section 3(k) on page
ten. Notice it keeps the qualifier: the Act says 'per se', which is narrower than the word software.
That distinction is the law."
**Then:** open **How the agent searched** and hold for three seconds.

## Shot 4 · 0:55–1:20 · A question from the other statute

**On screen:** type `how long does a trade mark registration last`.
**Say:** "Same system, different Act. Ten years, renewable, with the restoration window — every claim
carrying its page. This question was refused before I added the Trade Marks Act, which is the
clearest evidence that the corpus is what decides what the system can do."

## Shot 5 · 1:20–1:40 · The refusal

**On screen:** type `what is the trademark fee for a small enterprise`.
**Say:** "Now a question it can't answer. The fee amounts live in the Trade Marks Rules, not the Act.
So it refuses — and it refuses before the model is ever called, which means it cannot invent a
number and it costs nothing to say no."
**Then:** open **Sources** to show what it retrieved anyway.

## Shot 6 · 1:40–2:10 · The numbers

**On screen:** cut to the evaluation chart (`python -m scripts.make_charts`, then `analytics/charts/eval_summary.png`) or the RESULTS page.
**Say:** "On a fixed set of thirty-nine questions, it retrieves an expected page in the top five
seventy-nine percent of the time, and every answer it gives carries a citation. Three of five
off-topic questions are refused. The two that aren't are named in the report, along with the method."

## Shot 7 · 2:10–2:40 · What it cost to build

**On screen:** the architecture diagram, or a quick scroll of the commit history.
**Say:** "The language model was the smallest part of this. Whether a correct answer was even
reachable was decided by how I split the text, how I searched it, and how I judged a match good
enough. That's the part I'd defend in a viva."

---

## If something fails on camera

| Failure | What to do |
| --- | --- |
| Network drops, answer never arrives | Say "let me show the recorded run", cut to the screenshot |
| Streamlit is slow to start | Don't record the start; begin on the loaded page |
| A question refuses unexpectedly | Keep it in. Say "that's the guard being cautious — here's the trace showing why", then move on |
| Ingest was forgotten, sidebar shows 0 chunks | Stop, run `python -m scripts.ingest --reset`, restart the take |

## Narration tips

- Read the script twice aloud before recording; then speak from memory and let it be imperfect.
- Pause one beat after "it cannot answer from memory" — that's the line people remember.
- Never say "as you can see"; say what they should be seeing.

# Presentation checklist

The talk is given from the app's **Presentation** page. What to say, section by section, including the live
demo, a 7 to 8 minute version, a fallback plan and viva answers, is in [script.md](script.md).

## The day before

1. `git switch presentation` and `python -m pytest -q` (all tests should pass, fully offline).
2. `python scripts/check_demo.py`: dataset, saved results and embedding cache present, MiniLM loads without
   internet, every demo question behaves as verified. Fix anything marked FAIL.
3. If the laptop is new: follow [NEW_MACHINE_SETUP.md](NEW_MACHINE_SETUP.md) and unpack the artifact bundle
   (`python scripts/artifacts.py unpack finsearch-artifacts.zip`).
4. Read [script.md](script.md) aloud once with the app open; time yourself.

## Ten minutes before

1. Close heavy programs (they slow down Dense encoding).
2. `./run_app.sh`, open http://localhost:8501.
3. Warm up: **Search** with Hybrid Weighted, question "How does pre-market trading work?"; then **Compare
   models** once. The first search of each model builds its index (tens of seconds); later searches are fast.
4. Open **Presentation**, Section 1. Zoom the browser to 100 to 125%. Collapse the sidebar if the screen is small.

## During the talk

- Previous / Next are at the top and bottom of each section; the selector jumps to any section.
- Section 10 buttons open the demo pages with the question filled in; **Back to the presentation** returns to
  the same section.
- If something fails, follow the fallback plan in [script.md](script.md): the Query explorer shows the saved
  results of the demo questions without any model.

## Demo questions (verified on the final rankings)

| Purpose | Question | Expected |
|---|---|---|
| Keywords win | How does pre-market trading work? | BM25 relevant at rank 1; Dense none in top 100 |
| Meaning wins | Where does the money go when I buy stocks? | Dense relevant at rank 1; BM25 none in top 100 |
| Fusion wins | How do you determine the dividend payout date for Mutual Funds? | BM25 rank 3, Dense rank 7, Hybrid Weighted rank 1 |
| Everyone fails | Freelancing Tax implication | no relevant passage in any top 100 |

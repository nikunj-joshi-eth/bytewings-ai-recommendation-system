# Verification

Verified on Windows using 64-bit Python 3.11.15 and CPU inference. Automated tests reported 3 passed.

Evaluated user CF, item CF, genre content, and the hybrid on 200 held-out users. Verified ten distinct cold-start and personalized recommendations and exclusion of previously rated movies. Playwright captured both dashboard flows.

- [Observed dataset and split sizes](dataset.json)
- [Held-out evaluation](evaluation.json)
- [Artifact reproduction and launch commands](../README.md)

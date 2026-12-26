# Descent

An offline-first web app for learning deep learning from a regression background, ending with the design of a YouTube view predictor. Lessons, interactive figures, quizzes with spaced review, and Python exercises that check themselves.

It has no build step or dependencies. Progress is stored in the browser on each device.

- `lessons.js`: lesson text and questions
- `viz.js`: interactive figures
- `core.js`: review schedule and answer checking
- `exercises/`: starter code with tests. `examples/` has solved, similar problems and `solutions/` has the answers
- `sw.js`: saves everything for offline use. **Raise `VERSION` whenever a file changes**, or installed copies stay on the old one

Run it with `python -m http.server`, and the tests with `npm test`. `python tools/check_examples.py` runs the code shown in the lessons and examples. After editing a solution, delete the matching exercise and run `python tools/make_exercises.py`.

# Working on this together

The project has three parts. Each builds on the one before it.

| Part | Who | Looks after |
|---|---|---|
| 1. First model | [Aeternifrigus](https://github.com/Aeternifrigus) | the Python files in the main folder except `make_site.py`, `map/`, `tests/test_city.py` |
| 2. Rush hour | [ncr0z](https://github.com/ncr0z) | `real/` fetch, streets, timetable, match, demand, engine, simulate, export, validate; `live/`; `tests/test_real.py` |
| 3. Whole day | [cryptypus](https://github.com/cryptypus) | `real/` chaos, day, day_engine, tune_day, train_day, compare_day, sensitivity_day, chart_day, export_day, export_trips; `live24/`; `site/`; `make_site.py`; `tests/test_day.py` |

- Before you start: `git pull`.
- For a change, make a branch, push it and open a pull request: `git switch -c my-change`.
- Part 2 reads `city.py`, and part 3 reads part 2's files. Changing those can change later results, so ask that part's owner to review.
- Run `python -m pytest tests` before you push. Tests that need the big downloaded files skip themselves if the files are missing.

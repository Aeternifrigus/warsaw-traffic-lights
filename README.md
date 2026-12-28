# Warsaw traffic light simulation 

Three simulations of Warsaw's traffic lights, newest first. None of them is live traffic, and none of them knows the city's real light plans, which are not public.

1. **A whole day on the real street map** (`real/`, `live24/`): 2.5 million car trips, every bus and tram, weather and crashes. The main result.
2. **The two rush hours on the same map** (`real/`, `live/`).
3. **The first version** (`compare.py`, `map/`): 69 junctions and hand-made roads.

    pip install -r requirements.txt
    python -m real.compare_day 21000 30          # repeats the main table, about 10 minutes on 8 cores

That needs `data/runs`, `data/transit.npz` and `data/raw`, which git ignores: make them with the steps under "Run" further down.

## How the project is split

Each part builds on the one before it. See [CONTRIBUTING.md](CONTRIBUTING.md) for who looks after which files.

| Part | What it is | Main files |
|---|---|---|
| 1 | The first version: 69 junctions | `city.py`, `sim.py`, `policy.py`, `compare.py`, `map/` |
| 2 | Rush hours on the real street map | `real/streets.py`, `real/demand.py`, `real/simulate.py`, `live/` |
| 3 | A whole day, the learning agent and the website | `real/day.py`, `real/day_engine.py`, `real/train_day.py`, `live24/`, `site/` |

## Website

`site/` is the project website, with every bus and tram by number and a trip planner by car, bus or tram.

    python -m real.export_trips           # street times for the trip planner, needs the big data files
    python make_site.py                   # collects its data again after results change
    python -m http.server -d site         # then open http://localhost:8000

# A whole day

A learning agent against textbook lights, on days that neither had seen: other trips, crashes and demand than in practice, and weather from 2025 where practice used 2023 and 2024.

| Delay per car | Days | Textbook | Agent | Saved, all days together | Middle day | Better on | Worst day |
|---|---|---|---|---|---|---|---|
| **Final exam**, ordinary | 30 | 331 s | 310 s | **6.5%** (range 2.9 to 12.7%) | 5.7% | 27 | 6.8% worse |
| **Final exam**, 10% more cars and a stadium night | 30 | 836 s | 809 s | 3.3% (range -0.5 to 6.2%) | 3.9% | 25 | 46% worse |
| With 6 later days, ordinary | 36 | 328 s | 321 s | 2.1% (range -9.8 to 10.3%) | 5.7% | 32 | **4.1 times the delay** |
| With 6 later days, 10% more cars and a stadium night | 36 | 843 s | 846 s | -0.4% (range -13.4 to 5.6%) | 3.7% | 30 | **5.8 times the delay** |

**The agent usually helps a little, but it is not safe to use.** On most days it saves 4 to 6%. On one day of 36 (seed 31004, an easy day for textbook lights) it let the city jam solid. That one day uses up about two thirds of what it saves on all the others on ordinary days, and more than all of it when there are more cars.

How to read the table:

- The exam days, 21000 to 21029, were run once, after code, plans and agent were frozen (`results/exam/frozen.sha256`). Afterwards only the parts that print, collect and export results were changed.
- The 6 later days, 31000 to 31005, were chosen for the sensitivity test below, before anyone knew how they would go. They are listed because leaving out the collapse would be misleading.
- The range is where 95% of results fall when the days are redrawn at random. It cannot show how often a collapse happens: one in 36 is too few to tell.
- **There is no separate column for tuned timed lights.** 24 practice days of tuning gave a plan that saved 5% in total on other days but was 19% worse on one, so the textbook plan was kept. An earlier plan, tuned on 2019 traffic, made delay about 4 times as large on 2023 traffic.
- Five ways of holding cars back before a jam were tried. All were worse, and none is used.

![Delay per car by hour of the day, textbook lights and agent](results/delay_by_hour.svg)

All 36 days; numbers in `results/delay_by_hour.csv`.

## Does it survive other assumptions?

The same lights and agent, not retuned, on days 31000 to 31005. These include the collapse, which is why "all days together" is so much worse than the middle day. Plus means the agent saves delay.

| Assumption changed | Traffic | Middle day | Worst day | All days together | Better on |
|---|---|---|---|---|---|
| as assumed | ordinary | +7% | -306% | -21% | 5 of 6 |
| as assumed | 10% more | +4% | -477% | -18% | 5 of 6 |
| 30% of drivers use sat-navs | ordinary | +7% | -487% | -39% | 5 of 6 |
| 30% of drivers use sat-navs | 10% more | +4% | -266% | -15% | 5 of 6 |
| 70% of drivers use sat-navs | ordinary | +8% | -117% | -3% | 5 of 6 |
| 70% of drivers use sat-navs | 10% more | +4% | -397% | -18% | 4 of 6 |
| twice as many crashes block a lane | ordinary | +5% | -0% | +6% | 4 of 6 |
| twice as many crashes block a lane | 10% more | +2% | -12% | +0% | 4 of 6 |
| one detector in five is dead | ordinary | -4% | -244% | -20% | 2 of 6 |
| one detector in five is dead | 10% more | -2% | -486% | -26% | 0 of 6 |
| cars drive 10% slower | ordinary | +8% | -317% | -17% | 4 of 6 |
| cars drive 10% slower | 10% more | -0% | -442% | -26% | 2 of 6 |
| lights start at other times | ordinary | +6% | -379% | -29% | 5 of 6 |
| lights start at other times | 10% more | +8% | -473% | -18% | 5 of 6 |
| lights take 10% longer per round | ordinary | +8% | -46% | +3% | 5 of 6 |
| lights take 10% longer per round | 10% more | +3% | -207% | -10% | 5 of 6 |

Six days are few, so small differences between rows mean nothing. What does stand out: the agent's worst day at least doubles the delay in 13 of the 16 rows, so the collapse is not a quirk of one setting. And the agent depends on its detectors: with one in five dead, it loses to textbook lights even on the middle day.

## What is measured, estimated and assumed

- **Measured:** hourly car counts at 124 points in 2023, both directions (ZDM, the city's road authority). 231 counted directions could be placed on the map; 7 points could not. Traffic was about 14% lower than in 2019 at the points counted in both years.
- **Measured:** streets, lanes, banned turns and light positions (OpenStreetMap), the bus and tram timetable, and hourly weather.
- **Estimated:** where drivers go, and all traffic on uncounted streets. Counted roads match within about 3%, but that is what the fit aims for. At 158 junctions the model never saw, it is typically 33% off in the morning and 34% in the evening, correlation 0.53 and 0.55, with the total 4 to 5% too high. With a sixth of the counters hidden in turn, the hidden ones are typically 47% off, correlation 0.70, and 12% too low in total. The 2023 counts did not improve that typical error (43% with 2019 counts).
- **Assumed:** half of drivers pick the quickest route when they leave, half of crashes block a lane, 1 in 20 detectors is dead. How much demand differs from day to day is my choice, not a measurement.
- **Matched by hand:** car speed in the centre at peak, 24.1 km/h against TomTom's 24.5.
- **An advantage for textbook lights:** where the mapped lanes cannot carry the counted cars, lanes must be missing, so capacity is added. How much is worked out from the textbook green times.
- **Left out:** pedestrians beyond minimum green times, trams blocking each other, metro, and drivers who change route or stay at home because of a jam. That last one makes collapses worse here than they would be in reality.

## Run

    python -m real.compare_day table             # the table again from saved days, seconds
    python -m real.compare_day 31000 6 later     # the later days
    python -m real.sensitivity_day 31000 6       # other assumptions, about 17 minutes
    python -m real.chart_day                     # the chart
    python -m real.tune_day 45                   # look for a better timed plan, about an hour
    python -m real.train_day 45                  # train the agent, about an hour; replaces models/real_agent.npz
    python -m real.export_day ordinary_rl        # and trips, ordinary_fixed, artificial_fixed, artificial_rl, summary
    python -m http.server -d live24              # the map, at http://localhost:8000
    python -m real.validate junctions AM         # and PM: junctions the model never saw
    python -m pytest tests

After training again, use new exam days: these ones have been seen.

Car counts: Zarząd Dróg Miejskich, [traffic survey 2023](https://zdm.waw.pl/dzialania/badania-i-analizy/analiza-ruchu-na-drogach/analiza-ruchu-na-drogach-2023/). `results/day_11000.json` to `day_13011.json` are older runs on 2019 traffic and don't describe the city as it is now.

# The first version: 69 junctions

Rush hour on Warsaw's main roads: 69 junctions (50 with signals), 134 two-way roads, about 120,000 car trips an hour, every car simulated second by second. It compares a tuned fixed signal plan with a learning agent on identical traffic.

## Result (seconds of delay per car, 20 unseen hours each)

| Day | Fixed AM | Agent AM | Fixed PM | Agent PM |
|---|---|---|---|---|
| Ordinary | 125.3 | 121.8 | 118.7 | 114.8 |
| Unusual: same car numbers, different trips | 151.1 | 126.8 | 149.5 | 120.6 |
| 10% more cars | 161.9 | 145.5 | 158.4 | 143.8 |
| 20% fewer cars | 113.4 | 112.7 | 105.9 | 105.1 |

The agent won all 160 hours. On an ordinary day the lead is only about 3%. A purely adaptive rule (max-pressure) and a deep Q-network without the fixed plan both lost to the tuned fixed plan.

"Unusual" multiplies the demand on each route by a random factor (log-normal, sigma 0.5). That size is my choice, not a measured day-to-day variation.

## What is measured, estimated and assumed

- **Measured:** ZDM's 2019 counts, both directions, morning and evening peak hour, at 76 of the points in the report. I left out points I couldn't place safely on one road.
- **Map:** junction positions set by hand and checked against OpenStreetMap through the OSRM service. Road lengths are straight-line distance plus 10%. The list of roads, base lane numbers and which junctions are interchanges come from my knowledge of the city, not a survey.
- **Estimated:** routes. A distance-based first guess is scaled until counted roads match (all within 8%, most almost exactly). With a sixth of the counters hidden in turn, the typical error on hidden ones was 31% and the correlation 0.62.
- **Assumed:** 177 extra stop-line lanes, added so that no junction needs more than 75% of its time as green. The measured cars did get through, so the capacity must exist. `sensitivity.py` repeats the test at 65% and 85%: the agent still wins, by 2 to 6% on ordinary days and 14 to 21% on unusual ones.
- **Not available:** Warsaw's real city-wide signal plans. The fixed plan is a textbook plan improved by 400 rounds of search, for the average morning and evening.
- **Left out:** small junctions, pedestrians beyond minimum green times, trams, buses, crashes, and drivers changing route.
- **Reality check:** inner-city speed is 31 to 32 km/h here. TomTom's 2025 figure for the centre at peak is 24.5 km/h (10 km in 24.5 minutes), so the simulation is too fast.

Registered cars are not used to set traffic. Most registered cars aren't on the road in a given hour, so the road counts decide how many are.

## Run

    pip install -r requirements.txt
    python compare.py            # the comparison above, about 2 minutes on 2 cores
    python tune_fixed.py         # re-tune the fixed plans, about 10 minutes
    python train_agent.py        # retrain the agent, about 20 to 30 minutes
    python make_map.py && python -m http.server -d map    # the replay map
    python -m pytest tests

The agent is one small network shared by all junctions (policy.py), trained by evolution strategies on total city delay. It starts by following the fixed plan and learns when to leave it.

Counts: https://zdm.waw.pl/wp-content/uploads/2018/05/APR_ZDM_2019.pdf . Map data (c) OpenStreetMap contributors, ODbL.

# Rush hours on the real map (`real/`, `live/`)

The streets and traffic that the whole-day simulation is built on. It uses the full main-road network from OpenStreetMap and runs every bus and tram trip from the ZTM timetable through simulated car traffic. The junction model above and its results are unchanged.

- **Streets:** 2,830 km of one-way road pieces (tertiary and larger), with lanes, speed limits, bus lanes, 991 banned turns and 1,058 junctions with lights.
- **Timetable:** Tuesday 12 January 2027: 24,840 bus trips, 5,801 tram trips, 875,060 stop times. The full list is `results/timetable_20270112.csv.gz`.
- **Simulated:** 06:00-09:00 and 15:00-18:00, second by second. Buses queue with cars unless the street has a bus lane, wait at lights, never leave a stop early, and pass their delay on to the vehicle's next trip.

| | Morning | Evening |
|---|---|---|
| Cars setting off in the busiest hour | 168,246 | 172,960 |
| Bus / tram trips | 5,377 / 1,320 | 5,544 / 1,429 |
| Counted cars that get through | 97% | 96% |
| Typical error at a counter (fitted, so expected) | 2.8% | 3.1% |
| Bus stop calls less than 3 min late | 91% | 91% |
| Car speed within 5 km of the centre | 35 km/h | 34 km/h |

Limits:

- It is not live traffic. Car numbers come from the 2023 counts, as above.
- Traffic on uncounted streets is a rough estimate; the errors are listed above.
- This rush-hour version is too fast: TomTom gives 24.5 km/h for the centre at peak. Real buses will be later than here.
- Light timings are assumed. A car blocked for 20 seconds by a full street squeezes in, as in other queue models; without that the city can lock up.
- 27% of bus distance is on small streets that carry no modelled cars. Buses average 25 km/h there between stops.
- Left out: metro, trains, passengers, crashes, trams blocking each other.

Run:

    python -m real.fetch                 # downloads about 100 MB into data/raw
    python -m real.streets
    python -m real.timetable 20270112    # any day the feed covers, about a month ahead
    python -m real.simulate AM           # and PM, about a minute each
    python -m real.export map            # and AM, PM
    python -m http.server -d live
    python -m real.validate hidden AM 0  # folds 0 to 5; or: buses AM

Timetable: Zarzad Transportu Miejskiego w Warszawie, GTFS by Mikolaj Kuranowski (mkuran.pl/gtfs). Streets and bus shapes (c) OpenStreetMap contributors, ODbL.

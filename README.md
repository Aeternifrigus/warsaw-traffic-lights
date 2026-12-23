# Warsaw traffic light simulation

None of this is live traffic, and none of it knows the city's real light plans, which are not public.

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

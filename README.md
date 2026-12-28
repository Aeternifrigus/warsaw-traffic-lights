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

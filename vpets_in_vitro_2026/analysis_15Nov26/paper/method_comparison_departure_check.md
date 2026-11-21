# Logged-departure rule: check for `method_comparison` panels (a) and (b)

Written by `check_method_comparison_departure.py`. Old rule: departure = last rise of the logged 3-D distance from home through 0.05 mm before the breath. Robust rule: last rise through (rest level + 0.05 mm), rest level = median logged distance over the rest before the breath (from the previous return under 0.3 mm to the rise over 0.3 mm, without its first 0.3 s). Gap = time from the old-rule departure to the breath's rise (last sample under 0.3 mm before the peak).

## 1. Gap between the departure and the breath's rise

| Data set | Breaths | Gap, old rule: median (min–max), s | Gap, robust rule, s | Gap, rest-position rule, s | Rest level: median (min–max), mm | Abnormal (gap > 0.5 s) |
|---|---|---|---|---|---|---|
| Run A (VPETS, speckle) | 15 | 0.24 (0.19–0.90) | 0.19 (0.04–0.26) | 0.24 (0.19–0.68) | 0.040 (0.017–0.103) | 4 |
| Run B (VPETS, speckle) | 15 | 0.23 (0.21–2.02) | 0.13 (0.07–0.21) | 0.25 (0.21–0.32) | 0.072 (0.017–0.119) | 3 |
| Filmed run (edge) | 28 | 0.25 (0.19–0.30) | 0.18 (0.13–0.24) | 0.24 (0.21–0.26) | 0.035 (0.028–0.076) | 0 |

Abnormal breaths:

| Data set | Breath | Gap, old rule (s) | Gap, robust rule (s) | Gap, rest-position rule (s) | Rest level (mm) |
|---|---|---|---|---|---|
| Run A | 8 | 0.58 | 0.08 | 0.24 | 0.091 |
| Run A | 10 | 0.90 | 0.07 | 0.26 | 0.092 |
| Run A | 11 | 0.73 | 0.21 | 0.24 | 0.057 |
| Run A | 13 | 0.68 | 0.04 | 0.68 | 0.103 |
| Run B | 8 | 2.00 | 0.13 | 0.26 | 0.089 |
| Run B | 10 | 0.85 | 0.07 | 0.21 | 0.116 |
| Run B | 13 | 2.02 | 0.12 | 0.23 | 0.094 |

Breath numbers count from 1 within the run (filmed run: planned breath number; the video holds breaths 2–29).

## 2. Rows of panels (a) and (b) under each rule

Median (25th–75th percentile) over breaths. "From rest" is the logged 3-D distance from the rest position (median logged position over the rest before the breath). "Changed": breaths whose departure moved / whose detection is a different pulse (against the old rule; the edge detection does not depend on the departure).

| Row | Rule | Displacement from home (mm) | Displacement from rest (mm) | Delay (ms) | Early | Changed: departure / detection |
|---|---|---|---|---|---|---|
| VPETS 3 SD | old | 0.084 (0.051–0.108) | 0.078 (0.032–0.093) | +0 (-187 to +38) | 14 / 30 |  |
| VPETS 3 SD | old, abnormal excluded | 0.070 (0.041–0.088) | 0.070 (0.022–0.088) | +0 (-135 to +20) | 11 / 23 |  |
| VPETS 3 SD | robust (rest level + 0.05 mm) | 0.080 (0.060–0.108) | 0.087 (0.046–0.098) | -75 (-145 to -40) | 24 / 30 | 27 / 8 |
| VPETS 3 SD | 0.05 mm from the rest position | 0.076 (0.050–0.098) | 0.078 (0.028–0.093) | +15 (-135 to +40) | 13 / 30 | 23 / 6 |
| VPETS 5 SD | old | 0.092 (0.070–0.105) | 0.092 (0.076–0.103) | +30 (+3 to +60) | 7 / 30 |  |
| VPETS 5 SD | old, abnormal excluded | 0.089 (0.065–0.103) | 0.089 (0.070–0.097) | +20 (+5 to +35) | 5 / 23 |  |
| VPETS 5 SD | robust (rest level + 0.05 mm) | 0.095 (0.076–0.109) | 0.093 (0.082–0.108) | -50 (-108 to -2) | 22 / 30 | 27 / 6 |
| VPETS 5 SD | 0.05 mm from the rest position | 0.088 (0.067–0.105) | 0.092 (0.076–0.100) | +35 (+20 to +60) | 6 / 30 | 23 / 6 |
| VPETS 10 SD | old | 0.126 (0.104–0.143) | 0.122 (0.109–0.135) | +80 (+50 to +110) | 3 / 30 |  |
| VPETS 10 SD | old, abnormal excluded | 0.126 (0.108–0.138) | 0.120 (0.105–0.127) | +70 (+50 to +90) | 1 / 23 |  |
| VPETS 10 SD | robust (rest level + 0.05 mm) | 0.125 (0.104–0.135) | 0.120 (0.103–0.127) | +0 (-47 to +30) | 14 / 30 | 27 / 3 |
| VPETS 10 SD | 0.05 mm from the rest position | 0.125 (0.104–0.140) | 0.121 (0.107–0.131) | +90 (+60 to +108) | 2 / 30 | 23 / 3 |
| Edge T = 0.5 3 SD | old | 0.152 (0.140–0.173) | 0.157 (0.136–0.176) | +135 (+124 to +155) | 0 / 28 |  |
| Edge T = 0.5 3 SD | old, abnormal excluded | 0.152 (0.140–0.173) | 0.157 (0.136–0.176) | +135 (+124 to +155) | 0 / 28 |  |
| Edge T = 0.5 3 SD | robust (rest level + 0.05 mm) | 0.152 (0.140–0.173) | 0.157 (0.136–0.176) | +69 (+56 to +107) | 1 / 28 | 28 / 0 |
| Edge T = 0.5 3 SD | 0.05 mm from the rest position | 0.152 (0.140–0.173) | 0.157 (0.136–0.176) | +135 (+117 to +146) | 0 / 28 | 17 / 0 |
| Edge T = 0.5 5 SD | old | 0.441 (0.341–0.609) | 0.405 (0.328–0.588) | +278 (+245 to +308) | 0 / 28 |  |
| Edge T = 0.5 5 SD | old, abnormal excluded | 0.441 (0.341–0.609) | 0.405 (0.328–0.588) | +278 (+245 to +308) | 0 / 28 |  |
| Edge T = 0.5 5 SD | robust (rest level + 0.05 mm) | 0.441 (0.341–0.609) | 0.405 (0.328–0.588) | +200 (+191 to +235) | 0 / 28 | 28 / 0 |
| Edge T = 0.5 5 SD | 0.05 mm from the rest position | 0.441 (0.341–0.609) | 0.405 (0.328–0.588) | +272 (+239 to +301) | 0 / 28 | 17 / 0 |
| Edge T = 0.5 1 mm gate | old | 8.634 (8.314–9.011) | 8.609 (8.292–8.988) | +796 (+763 to +827) | 0 / 28 |  |
| Edge T = 0.5 1 mm gate | old, abnormal excluded | 8.634 (8.314–9.011) | 8.609 (8.292–8.988) | +796 (+763 to +827) | 0 / 28 |  |
| Edge T = 0.5 1 mm gate | robust (rest level + 0.05 mm) | 8.634 (8.314–9.011) | 8.609 (8.292–8.988) | +735 (+697 to +765) | 0 / 28 | 28 / 0 |
| Edge T = 0.5 1 mm gate | 0.05 mm from the rest position | 8.634 (8.314–9.011) | 8.609 (8.292–8.988) | +786 (+769 to +806) | 0 / 28 | 17 / 0 |
| Edge T = 0.25 3 SD | old | 0.279 (0.223–0.370) | 0.264 (0.214–0.362) | +234 (+209 to +266) | 0 / 28 |  |
| Edge T = 0.25 3 SD | old, abnormal excluded | 0.279 (0.223–0.370) | 0.264 (0.214–0.362) | +234 (+209 to +266) | 0 / 28 |  |
| Edge T = 0.25 3 SD | robust (rest level + 0.05 mm) | 0.279 (0.223–0.370) | 0.264 (0.214–0.362) | +171 (+162 to +196) | 0 / 28 | 28 / 0 |
| Edge T = 0.25 3 SD | 0.05 mm from the rest position | 0.279 (0.223–0.370) | 0.264 (0.214–0.362) | +229 (+202 to +268) | 0 / 28 | 17 / 0 |
| Edge T = 0.25 5 SD | old | 1.127 (1.021–1.234) | 1.096 (1.004–1.221) | +386 (+349 to +401) | 0 / 28 |  |
| Edge T = 0.25 5 SD | old, abnormal excluded | 1.127 (1.021–1.234) | 1.096 (1.004–1.221) | +386 (+349 to +401) | 0 / 28 |  |
| Edge T = 0.25 5 SD | robust (rest level + 0.05 mm) | 1.127 (1.021–1.234) | 1.096 (1.004–1.221) | +297 (+273 to +348) | 0 / 28 | 28 / 0 |
| Edge T = 0.25 5 SD | 0.05 mm from the rest position | 1.127 (1.021–1.234) | 1.096 (1.004–1.221) | +375 (+353 to +390) | 0 / 28 | 17 / 0 |
| Edge T = 0.25 1 mm gate | old | 9.944 (9.634–10.130) | 9.926 (9.628–10.102) | +856 (+817 to +868) | 0 / 28 |  |
| Edge T = 0.25 1 mm gate | old, abnormal excluded | 9.944 (9.634–10.130) | 9.926 (9.628–10.102) | +856 (+817 to +868) | 0 / 28 |  |
| Edge T = 0.25 1 mm gate | robust (rest level + 0.05 mm) | 9.944 (9.634–10.130) | 9.926 (9.628–10.102) | +771 (+762 to +815) | 0 / 28 | 28 / 0 |
| Edge T = 0.25 1 mm gate | 0.05 mm from the rest position | 9.944 (9.634–10.130) | 9.926 (9.628–10.102) | +839 (+809 to +865) | 0 / 28 | 17 / 0 |
| Speckle 3 noise units | old | 0.125 (0.102–0.183) | 0.129 (0.102–0.184) | +85 (+32 to +140) | 3 / 30 |  |
| Speckle 3 noise units | old, abnormal excluded | 0.128 (0.104–0.176) | 0.126 (0.103–0.181) | +100 (+55 to +140) | 1 / 23 |  |
| Speckle 3 noise units | robust (rest level + 0.05 mm) | 0.142 (0.114–0.152) | 0.132 (0.118–0.153) | +10 (-10 to +57) | 9 / 30 | 27 / 20 |
| Speckle 3 noise units | 0.05 mm from the rest position | 0.133 (0.108–0.158) | 0.134 (0.112–0.156) | +115 (+60 to +137) | 1 / 30 | 23 / 14 |
| Speckle 5 noise units | old | 0.336 (0.201–0.461) | 0.332 (0.209–0.469) | +240 (+140 to +270) | 2 / 30 |  |
| Speckle 5 noise units | old, abnormal excluded | 0.336 (0.205–0.456) | 0.333 (0.212–0.465) | +250 (+160 to +265) | 0 / 23 |  |
| Speckle 5 noise units | robust (rest level + 0.05 mm) | 0.380 (0.270–0.467) | 0.397 (0.257–0.480) | +160 (+130 to +207) | 2 / 30 | 27 / 18 |
| Speckle 5 noise units | 0.05 mm from the rest position | 0.332 (0.216–0.457) | 0.340 (0.209–0.458) | +245 (+165 to +287) | 0 / 30 | 23 / 14 |
| Speckle 10 noise units | old | 0.972 (0.644–1.160) | 1.008 (0.627–1.157) | +360 (+340 to +398) | 0 / 30 |  |
| Speckle 10 noise units | old, abnormal excluded | 1.047 (0.646–1.153) | 1.050 (0.638–1.163) | +360 (+295 to +370) | 0 / 23 |  |
| Speckle 10 noise units | robust (rest level + 0.05 mm) | 1.126 (0.759–1.208) | 1.129 (0.747–1.215) | +270 (+233 to +310) | 0 / 30 | 27 / 17 |
| Speckle 10 noise units | 0.05 mm from the rest position | 1.070 (0.705–1.188) | 1.109 (0.736–1.176) | +370 (+307 to +400) | 0 / 30 | 23 / 11 |

## 3. Reading

- The old rule misplaces the departure on 7 of 30 array-run breaths (rests 0.06–0.12 mm from home) and on none of the 28 filmed breaths. Dropping those breaths moves the published medians little: VPETS 10 SD +80 -> +70 ms, VPETS 3 SD +0 -> +0 ms (lower quartile -187 -> -135 ms, early 14/30 -> 11/23), speckle 3 units +85 -> +100 ms; displacements move by under 0.02 mm except speckle 10 units (0.97 -> 1.05 mm).
- The robust rule (rest level + 0.05 mm) does more than repair those breaths: because the rest level is above zero in every rest, it raises the bar for every breath and moves the departure later in almost all of them (median gap to the rise 0.24 -> 0.19 s in run A, 0.25 -> 0.18 s in the filmed run). Every delay drops by about 60–90 ms (VPETS 10 SD +80 -> +0 ms, edge T = 0.5 3 SD +135 -> +69 ms, speckle 3 units +85 -> +10 ms) and VPETS becomes "early" on most breaths (3 SD 24/30, 10 SD 14/30), although the phantom was by then a median 0.09 mm from its rest position at the 3 SD detection. This is a change of definition, not only a repair.
- The rest-position rule (0.05 mm of logged displacement from the rest position) repairs the abnormal breaths without raising the bar: VPETS 10 SD +90 ms (2/30 early), VPETS 3 SD +15 ms (13/30 early), edge T = 0.5 3 SD +135 ms, speckle 3 units +115 ms (1/30 early). It leaves 1 breath(s) with a gap over 0.5 s (the arm wandered more than 0.05 mm about its rest position during that rest).
- Rows materially affected by the flaw itself (old against old without the abnormal breaths): the VPETS 3 SD lower quartile and early count only; the edge rows are not affected at all. The displacement at detection is insensitive to the rule for VPETS and the edge tracker; for the speckle tracker it moves because the re-zero time moves with the departure.

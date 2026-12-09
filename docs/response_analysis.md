# API response analysis

20 hand-written reviews sent to `POST /predict` (model v1). **17/20 correct.** Server-side latency: median 13.9 ms, max 81.7 ms.

| Category | Correct | Avg confidence |
|---|---|---|
| clear | 4/4 | 0.99 |
| negation | 4/4 | 0.99 |
| mixed | 3/3 | 0.96 |
| sarcasm | 0/2 | 0.94 |
| short | 3/3 | 0.99 |
| domain | 1/2 | 0.76 |
| comparison | 2/2 | 0.79 |

| | Review | Expected | Predicted | Confidence |
|---|---|---|---|---|
| ✅ | Excellent quality, works perfectly and arrived two days early. | positive | positive | 0.99 |
| ✅ | Best headphones I have owned. The sound is rich and the battery lasts all week. | positive | positive | 0.99 |
| ✅ | Stopped working after two days. Complete waste of money. | negative | negative | 1.00 |
| ✅ | Arrived broken and customer support never replied to my emails. | negative | negative | 0.99 |
| ✅ | Not bad at all, does the job well. | positive | positive | 0.98 |
| ✅ | I can't complain, it is exactly what I needed. | positive | positive | 0.99 |
| ✅ | Not worth the price. I would not buy it again. | negative | negative | 1.00 |
| ✅ | It is not good, the strap broke within a week. | negative | negative | 0.99 |
| ✅ | The setup was a bit confusing, but once running it works great and I love it. | positive | positive | 0.98 |
| ✅ | Looks beautiful, but it overheats constantly and the battery dies in an hour. | negative | negative | 0.97 |
| ✅ | Fast delivery and nice packaging, sadly the product itself is useless. | negative | negative | 0.91 |
| ❌ | Oh great, another charger that lasts exactly one day. Just what I wanted. | negative | positive | 0.97 |
| ❌ | Wow, five stars for teaching me patience while waiting for it to turn on. | negative | positive | 0.92 |
| ✅ | Love it! | positive | positive | 0.99 |
| ✅ | Junk. | negative | negative | 0.99 |
| ✅ | Worth every rupee. | positive | positive | 0.98 |
| ❌ | The kettle boils water in under two minutes and the auto shut-off works every time. | positive | negative | 0.52 |
| ✅ | The phone case cracked when it fell from the table, it offered zero protection. | negative | negative | 0.99 |
| ✅ | My old cheap mouse was better than this expensive one. | negative | negative | 0.62 |
| ✅ | Much better than the brand I used before, and half the price. | positive | positive | 0.97 |

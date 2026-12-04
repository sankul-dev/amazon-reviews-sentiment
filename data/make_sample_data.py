"""
Creates a small sample dataset (data/sample_reviews.csv) so the project runs
out of the box without downloading anything.

For real training, download the public Amazon reviews dataset (see README)
and save it as data/amazon_reviews.csv with columns: review_text, rating
"""
import csv
import random
from pathlib import Path

random.seed(42)

products = ["headphones", "phone case", "charger", "kettle", "backpack", "keyboard",
            "water bottle", "mouse", "power bank", "desk lamp", "shoes", "smart watch"]

positive = [
    "Really happy with this {p}, works exactly as described.",
    "Great quality {p} for the price. Would buy again.",
    "The {p} arrived early and the build quality is excellent.",
    "Love it! My {p} has been working perfectly for two months.",
    "Five stars. The {p} is solid, light and easy to use.",
    "Excellent {p}, my whole family uses it now.",
    "Battery life on this {p} is amazing, very satisfied.",
    "Good value. The {p} feels premium and looks nice.",
    "Packaging was neat and the {p} works great out of the box.",
    "Best {p} I have bought online, highly recommended.",
    "Not bad at all, the {p} does the job well.",
    "I was doubtful at first but the {p} turned out to be great.",
]

negative = [
    "The {p} stopped working after one week. Very disappointed.",
    "Poor quality {p}, it broke the first time I used it.",
    "Do not buy this {p}. Waste of money.",
    "The {p} arrived damaged and customer support never replied.",
    "Terrible {p}, nothing like the pictures.",
    "Cheap plastic, the {p} feels like a toy. Returning it.",
    "My {p} overheats and the battery dies quickly.",
    "Worst purchase this year, the {p} is useless.",
    "The {p} is not worth the price, stopped charging in days.",
    "Expected better. The {p} has a defect and the refund is still pending.",
    "Not good. The {p} is noisy and uncomfortable.",
    "I wanted to like this {p} but it failed after a month.",
]

extras_pos = ["", " Delivery was quick.", " Thanks seller!", " Recommended."]
extras_neg = ["", " Delivery was late too.", " Avoid.", " Asked for a return."]

rows = []
for _ in range(400):
    p = random.choice(products)
    if random.random() < 0.5:
        text = random.choice(positive).format(p=p) + random.choice(extras_pos)
        rating = random.choice([4, 5])
    else:
        text = random.choice(negative).format(p=p) + random.choice(extras_neg)
        rating = random.choice([1, 2])
    rows.append((text, rating))

# a few neutral 3-star reviews: the training script drops these on purpose
for _ in range(20):
    rows.append((f"The {random.choice(products)} is okay, nothing special.", 3))

random.shuffle(rows)
out = Path(__file__).parent / "sample_reviews.csv"
with out.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["review_text", "rating"])
    w.writerows(rows)
print(f"Wrote {len(rows)} rows to {out}")

"""Read-aloud prompt sets for human recording. Numbers are written as digits (the transcript convention).
python collect/gen_prompts.py -> collect/prompts.json  ({"sets": [[{id,text}, ...] x N]})
"""
import json, random, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import med_synth as m
m.BP_VAL = ["140/90", "160/100", "120/80", "150/95", "130/85", "180/110"]
m.SUGAR_VAL = ["200", "300", "180", "400", "140", "250"]
random.seed(7)
seen, out = set(), []
while len(out) < 1600:
    t = m.doctor() if random.random() < .45 else m.patient()
    if t not in seen: seen.add(t); out.append(t)
# make sure every symptom, term and drug appears at least twice across the pool
for w in m.SYMPTOM:  out += [f"ڈاکٹر صاحب مجھے {random.choice(m.DURATION)} {w}" for _ in range(2)]
for w in m.TESTS:   out += [f"کیا مجھے {w} کروانا پڑے گا؟", f"آپ کا {w} کل صبح ہوگا"]
for w in m.TERM_EN:  out += [f"ڈاکٹر صاحب کیا یہ {w} کی وجہ سے ہے؟", f"آپ کو {w} کے بارے میں بتاتا ہوں"]
for w in m.DRUG:     out += [f"یہ {w} {random.choice(m.FREQ)} لینی ہے", f"میں پہلے {w} لے رہا تھا"]
random.shuffle(out); out = list(dict.fromkeys(out))
SET = 80
sets = [[{"id": f"s{si:02d}_{j:02d}", "text": t} for j, t in enumerate(out[si * SET:(si + 1) * SET])] for si in range(len(out) // SET)]
json.dump({"sets": sets}, open(os.path.join(os.path.dirname(__file__), "prompts.json"), "w"), ensure_ascii=False, indent=0)
print(len(out), "prompts in", len(sets), "sets of", SET)

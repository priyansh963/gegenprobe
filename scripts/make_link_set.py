"""Write datasets/hard_links.csv: mentions in wordings the concept list does not contain.

Each row says which standard concept the mention means, or 'none' when it is a real condition or medicine
that is NOT in our concept list (a linker must then say 'none' instead of guessing).
The set is written BEFORE any linker was scored on it, and the concept list is not edited afterwards.
Half is 'dev' (used to choose the similarity cut-off), half is 'test' (scored once).
Where he fills his_concept, that wins.
"""
import csv

ROWS = [
    ("reduced red blood cell count", "anemia"),
    ("elevated blood pressure", "essential hypertension"), ("BP persistently high", "essential hypertension"),
    ("adult-onset diabetes", "diabetes mellitus type 2"), ("non-insulin-dependent diabetes", "diabetes mellitus type 2"),
    ("blood fats too high", "hyperlipidemia"), ("clogged heart arteries", "ischemic heart disease"),
    ("coronary disease", "ischemic heart disease"), ("infarct of the heart muscle", "heart attack"),
    ("cerebral infarction", "stroke"), ("carcinoma of the breast", "breast cancer"),
    ("carcinoma of the colon", "colon cancer"), ("stomach acid coming up", "acid reflux"),
    ("bronchial asthma", "asthma"), ("irregular heart rhythm", "atrial fibrillation"),
    ("pins and needles from a trapped wrist nerve", "carpal tunnel syndrome"),
    ("sinus trouble lasting months", "chronic sinusitis"),
    ("kidney disease caused by diabetes", "disorder of kidney due to diabetes mellitus"),
    ("clouding of the lens, early stage", "early cataract"), ("widespread muscle pain syndrome", "fibromyalgia"),
    ("uric acid joint disease", "gout"), ("blood glucose too high", "hyperglycemia"),
    ("very high blood triglycerides", "hypertriglyceridemia"), ("low thyroid function", "hypothyroidism"),
    ("nerve damage from diabetes", "neuropathy due to type 2 diabetes mellitus"),
    ("worn knee joints", "osteoarthritis of knee"), ("weak porous bones", "osteoporosis"),
    ("growth in the bowel lining", "polyp of colon"), ("autoimmune joint inflammation", "rheumatoid arthritis"),
    ("fits", "seizure disorder"), ("stopping breathing at night", "sleep apnea"),
    ("TB infection of the lungs", "tuberculosis"), ("swelling around the ankles", "ankle swelling"),
    ("tightness in the chest", "chest pain"), 
    ("breathless on climbing stairs", "shortness of breath"), ("glycosylated haemoglobin", "hba1c"),
    ("bad LDL", "ldl cholesterol"), ("upper blood pressure reading", "systolic blood pressure"),
    ("lower blood pressure number", "diastolic blood pressure"), ("weight to height ratio", "bmi"),
    ("Panadol", "acetaminophen"), ("Brufen", "ibuprofen"), ("Coumadin", "warfarin"), ("Plavix", "clopidogrel"),
    ("Norvasc", "amlodipine"),
    # real things we do NOT have a concept for
    ("hepatitis B", "none"), ("appendicitis", "none"), ("atorvastatin 20 mg", "none"), ("broken wrist", "none"),
    ("psoriasis", "none"), ("depression", "none"), ("migraine with aura", "none"), ("glaucoma", "none"),
    ("kidney stones", "none"), ("thyroid cancer", "none"), ("pneumonia", "none"), ("vitamin D deficiency", "none"),
    ("lung cancer", "none"),
]
# Decided by him in a question round (12 Dec): mention -> concept
DECIDED = {}

with open("datasets/hard_links.csv", "w", newline="") as out:
    writer = csv.writer(out)
    writer.writerow(["id", "mention", "concept", "split", "his_concept"])
    for number, (mention, concept) in enumerate(ROWS, 1):
        writer.writerow([f"L{number:03}", mention, concept, "dev" if number % 2 else "test", DECIDED.get(mention, "")])
print(len(ROWS), "rows written to datasets/hard_links.csv")

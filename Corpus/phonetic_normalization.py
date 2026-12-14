"""
Phonetic normalization of Bangla-English code-mixed menstrual-health text (MHC, Fig. 3).

x~ = N(x; P): digit -> Bangla number words, acronym spelling (e.g. PCOS -> "পি সি ও এস"),
token-level replacement of English medical terms with Bangla-readable forms using the
pronunciation dictionary P (PRONUNCIATION_MAP), and a few Bangla pronunciation fixes.

The normalized text is used ONLY to synthesize the Edge-TTS targets; the TTS models are
trained and evaluated on the original raw code-mixed text.

This is the exact normalizer that produced the tts_text column of
Dataset/Test/Menstrual_Health_Test_1000.csv (reproduces all 1,000 rows).

    python Corpus/phonetic_normalization.py "PCOS হলে hormone imbalance হতে পারে।"
    python Corpus/phonetic_normalization.py --csv Dataset/Test/Menstrual_Health_Test_1000.csv --check
"""
import re


PRONUNCIATION_MAP = { 
    "PCOS": "পি সি ও এস",
    "PMS": "পি এম এস",
    "PMDD": "পি এম ডি ডি",
    "UTI": "ইউ টি আই",
    "endometriosis": "এন্ডোমেট্রিওসিস",
    "fibroid": "ফাইব্রয়েড",
    "anemia": "অ্যানিমিয়া",
    "thyroid": "থাইরয়েড",
    "cyst": "সিস্ট",
    "syndrome": "সিনড্রোম",
    "cortisol": "কর্টিসল",  
    "diarrhoea": "ডায়রিয়া",
    "diarrhea": "ডায়রিয়া",
    "diarhoea": "ডায়রিয়া",   
    "period": "পিরিয়ড",
    "menstrual": "মেনস্ট্রুয়াল",
    "cycle": "সাইকেল",
    "ovulation": "ওভুলেশন",
    "uterus": "ইউটেরাস",
    "uterine": "ইউটেরাইন",
    "pelvic": "পেলভিক",
    "pain": "পেইন",
    "cramps": "ক্র্যাম্পস",
    "bloating": "ব্লোটিং",
    "fatigue": "ফ্যাটিগ",
    "nausea": "নজিয়া",
    "vomiting": "ভমিটিং",
    "dizziness": "ডিজিনেস",
    "discharge": "ডিসচার্জ",
    "bleeding": "ব্লিডিং",
    "heavy": "হেভি",
    "irregular": "ইরেগুলার",
    "delay": "ডিলে", 
    "hormone": "হরমোন",
    "hormonal": "হরমোনাল",
    "imbalance": "ইমব্যালান্স",
    "fluctuation": "ফ্লাকচুয়েশন",
    "doctor": "ডাক্তার", 
    "consult": "কনসাল্ট",
    "consultation": "কনসালটেশন",
    "evaluation": "ইভ্যালুয়েশন",
    "diagnosis": "ডায়াগনোসিস",
    "treatment": "ট্রিটমেন্ট",
    "therapy": "থেরাপি",
    "surgery": "সার্জারি",
    "hospital": "হাসপাতাল",
    "emergency": "ইমার্জেন্সি",
    "infection": "ইনফেকশন",
    "inflammation": "ইনফ্ল্যামেশন",
   
    "vitamin": "ভিটামিন",
    "protein": "প্রোটিন",
    "fiber": "ফাইবার",
    "balanced": "ব্যালান্সড",
    "hydration": "হাইড্রেশন",
    "caffeine": "ক্যাফেইন",
    "magnesium": "ম্যাগনেসিয়াম",
    "omega": "ওমেগা",
    "healthy": "হেলদি",
    "exercise": "এক্সারসাইজ",
    "yoga": "ইয়োগা",
    "stress": "স্ট্রেস",
    "sleep": "স্লিপ",
    "tracking": "ট্র্যাকিং",
    "routine": "রুটিন",  
    "surgery": "সার্জারি",
    "Surgery": "সার্জারি",
"amenorrhea": "এমেনোরিয়া",
"menorrhagia": "মেনোরেজিয়া",
"dysmenorrhea": "ডিসমেনোরিয়া",
"migraine": "মাইগ্রেন",
"ovulation": "ওভুলেশন",
"ovary": "ওভারি",
"ovaries": "ওভারিজ",
"endometrial": "এন্ডোমেট্রিয়াল",
"torsion": "টরশন",
"rupture": "রাপচার",
"postpartum": "পোস্টপার্টাম",
"laparoscopy": "ল্যাপারোস্কপি",
"perimenopause": "পেরিমেনোপজ",
"menopause": "মেনোপজ",
"estrogen": "ইস্ট্রোজেন",
"progesterone": "প্রোজেস্টেরন",
"insulin resistance": "ইনসুলিন রেজিস্ট্যান্স",
"cortisol": "কর্টিসল",
"thyroid": "থাইরয়েড",
"ovulation": "ওভুলেশন",
"constipation": "কনস্টিপেশন",
"acidity": "অ্যাসিডিটি",
"burning sensation": "বার্নিং সেনসেশন",
"leakage": "লিকেজ",
"spotting": "স্পটিং",
"clotting": "ক্লটিং",
"pressure": "প্রেশার",
"weakness": "উইকনেস",
"irritability": "ইরিটেবিলিটি",
"fatigue": "ফ্যাটিগ",
"vitamin c": "ভিটামিন সি",
"vitamin d": "ভিটামিন ডি",
"electrolyte": "ইলেক্ট্রোলাইট",
"carbohydrate": "কার্বোহাইড্রেট",
"processed food": "প্রসেসড ফুড",
"whole grain": "হোল গ্রেইন",
"junk food": "জাঙ্ক ফুড",
"dark chocolate": "ডার্ক চকলেট",
"ginger": "জিঞ্জার",
"chamomile": "ক্যামোমাইল",
"peppermint": "পেপারমিন্ট",
"alcohol": "অ্যালকোহল",
"fertility": "ফার্টিলিটি",
"infertility": "ইনফার্টিলিটি",
"conceiving": "কনসিভিং",
"pregnant": "প্রেগন্যান্ট",
"pregnancy": "প্রেগন্যান্সি",
"ovulation tracking": "ওভুলেশন ট্র্যাকিং",
"blood pressure": "ব্লাড প্রেশার",
"hemoglobin": "হিমোগ্লোবিন",
"diagnostic": "ডায়াগনস্টিক",
"scan": "স্ক্যান",
"report": "রিপোর্ট",
"evaluation": "ইভ্যালুয়েশন",
"heat pad": "হিট প্যাড",
"heating pad": "হিটিং প্যাড",
"hot water bag": "হট ওয়াটার ব্যাগ",
"tens machine": "টেনস মেশিন",
"massage": "ম্যাসাজ",
"deep breathing": "ডিপ ব্রিদিং",
"meditation": "মেডিটেশন",
"সেবা": "শেবা",
"সামান্য": "শামান্য",
"ছোট": "ছোটো",
"ছোটও": "ছোটো",
"সকল": "শকল",
"low": "লোউ",
"Low": "লোউ",
"অন্তর্বাস": "অন্তরবাশ",
"anxiety": "অ্যাংজাইটি",
"Anxiety": "অ্যাংজাইটি",
"gynecologist": "গাইনোকোলজিস্ট",
"gynaecologist": "গাইনোকোলজিস্ট",
"Gynecologist": "গাইনোকোলজিস্ট",
"Gynaecologist": "গাইনোকোলজিস্ট",
"iron": "আইরন",
"early": "আরলি",
"acne": "অ্যাকনে",
"diet": "ডাইট",
"কমাই": "কমাই",
"migraine": "মাই গ্রেইন",
"betha": "ব্যথা",
"period": "পিরিয়ড",
"pain": "পেইন",
"delay": "ডিলেই",
"journey": "জারনি",
"সুরক্ষা": "শুরোক্খা",
"calcium": "ক্যালসিয়াম",
"protein": "প্রোটিন",
"biological": "বায়োলজিকাল",
"common": "কমন",
"pause": "পজ",
"দুরবলতা": "দুরবলতা",  
"ক্যালসিয়াম": "ক্যালশিয়াম",
"প্রোটিন": "প্রোটিন",   
"10": "দশ",
"9": "নয়",
"8": "আট",
"7": "শাত",   
"6": "ছয়",
"5": "পাঁচ",
"4": "চার",
"3": "তিন",
"2": "দুই",
"1": "এক",
"0": "শূন্য",
"প্রয়োজন": "প্রোয়োজন",
    "প্রয়োজন": "প্রোয়োজন",
    "শেয়ার": "শেয়ার",
    "শেয়ার": "শেয়ার",
    "সমস্যা": "শমোস্সা",
    "সমস্যার": "শমোস্সার",
    "স্বাভাবিক": "শাভাবিক",
    "দুর্বলতা": "দুর্বলতা",
    "normal": "নরমাল",
    "slow": "স্লো",
"care": "কেয়ার",
"against": "এগেইনস্ট",
"changes": "চেঞ্জেস",
"change": "চেঞ্জ",
"cycle": "সাইকেল",
"science": "সায়েন্স",
"detol": "ডেটল",
"dettol": "ডেটল",
"savlon": "স্যাভলন",
"fibre": "ফাইবার",
"fiber": "ফাইবার",
"magnesium": "ম্যাগনেসিয়াম",
"magneshium": "ম্যাগনেসিয়াম",
"breath": "ব্রেথ",
"breathe": "ব্রিদ",
"bladder": "ব্লাডার",
"severe": "সিভিয়ার",
"সায়েন্স": "সায়েন্স",
"কেয়ার": "কেয়ার",
"ডেটল": "ডেটল",
"স্যাভলন": "স্যাভলন",
"ফাইবার": "ফাইবার",
"ম্যাগনেসিয়াম": "ম্যাগনেসিয়াম",
"ঠিক": "ঠিক",
"ব্রেথ": "ব্রেথ",
"নরমাল": "নরমাল",
"spotting": "স্পটিং",
"problem": "প্রবলেম",
"sugar": "সুগার",
"massage": "ম্যাসাজ",
"sugar": "শুগার",
"Sugar": "শুগার",
"positive": "পোজিটিভ",
"Positive": "পোজিটিভ",
"negative": "নেগেটিভ",
"Negative": "নেগেটিভ",
"bladder": "ব্লাডার",
"severe": "সিভিয়ার",
"chronic": "ক্রনিক",
"natural": "ন্যাচারাল",
"মাসিক": "মাশিক",
    "সমস্যা": "শমোস্সা",
    "সমাধান": "শমাধান",
    "সমৃদ্ধ": "শোম্ব্রিদ্ধ",
    "স্বাস্থ্য": "শাস্থ্য",
    "সঠিক": "শঠিক",
    "সাধারণ": "শাধারণ",
    "সেটা": "শেটা",
    "সেইটা": "শেইটা",
    "সময়": "শময়",
    "সকাল": "শকাল",
    "সচেতন": "শচেতন",
    "ছোট": "ছোটো",
    "ছোটও": "ছোটো",
     "ছয়টা": "ছয়টা",
    "ছয় টা": "ছয়টা",
    "সকল": "শকল",
    "অন্তর্বাস": "অন্তরবাশ",
    "সুরক্ষা": "শুরোক্খা",
     "সমস্যা": "শমোস্সা",
     "মাস": "মাশ",
    "সাড়ে": "শাড়ে",
    "প্রয়োজন": "প্রোয়োজন",
    "প্রয়োজন": "প্রোয়োজন",
"শেয়ার": "শেয়ার",
"শেয়ার": "শেয়ার",
"সমস্যা": "শমোস্সা",
"সমস্যার": "শমোস্সার",
"স্বাভাবিক": "শাভাবিক",   
"দুর্বলতা": "দুর্বলতা",
"body": "বডি",
"sign": "সাইন",
"signs": "সাইনস",
"relaxation": "রিল্যাক্সেশন",
"technique": "টেকনিক",
"tired": "টাইয়ার্ড",
"untreated": "আনট্রিটেড",
"chronic": "ক্রনিক",
"natural": "ন্যাচারাল",
"usual": "ইউজুয়াল",
"unusual": "আনইউজুয়াল",
"positive": "পজিটিভ",
"negative": "নেগেটিভ",
"severe": "সিভিয়ার",
"bladder": "ব্লাডার",
"relaxation technique": "রিল্যাক্সেশন টেকনিক",
"উন্নত": "উন্নতো",
"উন্নতো": "উন্নতো",
"সিদ্ধান্ত": "শিধ্ধান্তো",
"সিদ্ধান্তে": "শিধ্ধান্তে",
"সমস্যা": "শমোস্সা",
"ঘন": "ঘনও",  
"muscle": "মাসল",
"Muscle": "মাসল",
"relax": "রিল্যাক্স",
"Relax": "রিল্যাক্স",
"pad": "প্যাড",
"Pad": "প্যাড",
"try": "ট্রাই",
"Try": "ট্রাই",
"blood": "ব্লাড",
"Blood": "ব্লাড",
"clot": "ক্লট",
"Clot": "ক্লট",
"bone": "বোন",
"Bone": "বোন",
"cancer": "ক্যান্সার",
"Cancer": "ক্যান্সার",
"patience": "পেশেন্স",
"Patience": "পেশেন্স",
"guess": "গেস",
"Guess": "গেস",
"nausea": "নজিয়া",          
"Nausea": "নজিয়া",
"protein": "প্রোটিন",
"Protein": "প্রোটিন",
"clotting": "ক্লটিং",
"Clotting": "ক্লটিং",
"pattern": "প্যাটার্ন",
"Pattern": "প্যাটার্ন",
"synthetic": "সিনথেটিক",
"Synthetic": "সিনথেটিক",
"ঠিক": "ঠীক",        
"back": "বেক",

"Vulvodynia": "ভুলভোডিনিয়া",
"vulvodynia": "ভুলভোডিনিয়া",

"Vaginismus": "ভ্যাজিনিজমাস",
"vaginismus": "ভ্যাজিনিজমাস",

"Adenomyosis": "অ্যাডেনোমায়োসিস",
"adenomyosis": "অ্যাডেনোমায়োসিস",

"Anovulation": "অ্যানোভিউলেশন",
"anovulation": "অ্যানোভিউলেশন",

"Dyspareunia": "ডিসপারুনিয়া",
"dyspareunia": "ডিসপারুনিয়া",

"Oligomenorrhea": "অলিগোমেনোরিয়া",
"oligomenorrhea": "অলিগোমেনোরিয়া",

"Polymenorrhea": "পলিমেনোরিয়া",
"polymenorrhea": "পলিমেনোরিয়া",

"Metrorrhagia": "মেট্রোরেজিয়া",
"metrorrhagia": "মেট্রোরেজিয়া",

"Hypomenorrhea": "হাইপোমেনোরিয়া",
"hypomenorrhea": "হাইপোমেনোরিয়া",

"Hematometra": "হেমাটোমেট্রা",
"hematometra": "হেমাটোমেট্রা",

"Mittelschmerz": "মিটেলশমার্টস",
"mittelschmerz": "মিটেলশমার্টস",

"Dysmenorrhea": "ডিসমেনোরিয়া",
"dysmenorrhea": "ডিসমেনোরিয়া",

"Dysphoria": "ডিসফোরিয়া",
"dysphoria": "ডিসফোরিয়া",

"dysphoric": "ডিসফোরিক",
"Dysphoric": "ডিসফোরিক",

"Mastalgia": "মাস্টালজিয়া",
"mastalgia": "মাস্টালজিয়া",

"Edema": "ইডিমা",
"edema": "ইডিমা",

"Myomectomy": "মায়োমেকটোমি",
"myomectomy": "মায়োমেকটোমি",

"Hysterectomy": "হিস্টেরেকটোমি",
"hysterectomy": "হিস্টেরেকটোমি",

"Laparoscopy": "ল্যাপারোস্কোপি",
"laparoscopy": "ল্যাপারোস্কোপি",

"Menorrhagia": "মেনোরেজিয়া",
"menorrhagia": "মেনোরেজিয়া",

"Endometriosis": "এন্ডোমেট্রিওসিস",
"endometriosis": "এন্ডোমেট্রিওসিস",

"Endometrial": "এন্ডোমেট্রিয়াল",
"endometrial": "এন্ডোমেট্রিয়াল",

"endometrium": "এন্ডোমেট্রিয়াম",
"Endometrium": "এন্ডোমেট্রিয়াম",

"Intermenstrual": "ইন্টারমেন্সট্রুয়াল",
"intermenstrual": "ইন্টারমেন্সট্রুয়াল",

"Insufficiency": "ইনসাফিশেন্সি",
"insufficiency": "ইনসাফিশেন্সি",

"Stenosis": "স্টেনোসিস",
"stenosis": "স্টেনোসিস",

"Adhesion": "অ্যাডহেশন",
"adhesion": "অ্যাডহেশন",

"Implantation": "ইমপ্ল্যান্টেশন",
"implantation": "ইমপ্ল্যান্টেশন",

"Imperforate": "ইমপার্ফোরেট",
"imperforate": "ইমপার্ফোরেট",


# --- Anatomy Terms ---
"vulva": "ভুলভা",
"Vulva": "ভুলভা",

"cervix": "সার্ভিক্স",
"Cervix": "সার্ভিক্স",

"cervical": "সার্ভিকাল",
"Cervical": "সার্ভিকাল",

"uterine": "ইউটেরাইন",
"Uterine": "ইউটেরাইন",

"uterus": "ইউটেরাস",
"Uterus": "ইউটেরাস",

"ovarian": "ওভেরিয়ান",
"Ovarian": "ওভেরিয়ান",

"ovary": "ওভারি",
"Ovary": "ওভারি",

"fallopian": "ফালোপিয়ান",
"Fallopian": "ফালোপিয়ান",

"vaginal": "ভ্যাজাইনাল",
"Vaginal": "ভ্যাজাইনাল",

"Vagina": "ভ্যাজাইনা",
"vagina": "ভ্যাজাইনা",

"fornix": "ফর্নিক্স",
"Fornix": "ফর্নিক্স",

"hymen": "হাইমেন",
"Hymen": "হাইমেন",

"pelvic": "পেলভিক",
"Pelvic": "পেলভিক",

"polyp": "পলিপ",
"Polyp": "পলিপ",


# --- Hormones & Biochemistry ---
"estrogen": "এস্ট্রোজেন",
"Estrogen": "এস্ট্রোজেন",

"progesterone": "প্রোজেস্টেরোন",
"Progesterone": "প্রোজেস্টেরোন",

"prostaglandin": "প্রোস্টাগ্ল্যান্ডিন",
"Prostaglandin": "প্রোস্টাগ্ল্যান্ডিন",

"cortisol": "কর্টিসল",
"Cortisol": "কর্টিসল",

"luteal": "লুটিয়াল",
"Luteal": "লুটিয়াল",

"follicular": "ফলিকিউলার",
"Follicular": "ফলিকিউলার",

"hormonal": "হরমোনাল",
"Hormonal": "হরমোনাল",

"insulin": "ইনসুলিন",
"Insulin": "ইনসুলিন",

"Inositol": "ইনোসিটল",
"inositol": "ইনোসিটল",

"Myo-inositol": "মায়ো-ইনোসিটল",
"myo-inositol": "মায়ো-ইনোসিটল",

"D-chiro-inositol": "ডি-কায়রো-ইনোসিটল",
"d-chiro-inositol": "ডি-কায়রো-ইনোসিটল",

"Müllerian": "মিউলেরিয়ান",
"müllerian": "মিউলেরিয়ান",

"AMH": "এ-এম-এইচ",


# --- Symptoms & Signs ---
"bloating": "ব্লোটিং",
"Bloating": "ব্লোটিং",

"spotting": "স্পটিং",
"Spotting": "স্পটিং",

"cramping": "ক্র্যাম্পিং",
"Cramping": "ক্র্যাম্পিং",

"cramps": "ক্র্যাম্পস",
"Cramps": "ক্র্যাম্পস",

"nausea": "নোজিয়া",
"Nausea": "নোজিয়া",

"diarrhea": "ডায়ারিয়া",
"Diarrhea": "ডায়ারিয়া",

"stinging": "স্টিংগিং",
"Stinging": "স্টিংগিং",

"sensation": "সেনসেশন",
"Sensation": "সেনসেশন",

"retention": "রিটেনশন",
"Retention": "রিটেনশন",

"instability": "ইনস্টাবিলিটি",
"Instability": "ইনস্টাবিলিটি",

"discomfort": "ডিসকমফোর্ট",
"Discomfort": "ডিসকমফোর্ট",

"dysfunction": "ডিসফাংশন",
"Dysfunction": "ডিসফাংশন",

"irritation": "ইরিটেশন",
"Irritation": "ইরিটেশন",

"irregularity": "ইরেগিউলারিটি",
"Irregularity": "ইরেগিউলারিটি",

"irregular": "ইরেগিউলার",
"Irregular": "ইরেগিউলার",

"scarring": "স্ক্যারিং",
"Scarring": "স্ক্যারিং",

"enlarged": "এনলার্জড",
"Enlarged": "এনলার্জড",


# --- Treatments & Procedures ---
"NSAIDs": "এন-সেইডস",

"Ibuprofen": "আইবিউপ্রোফেন",
"ibuprofen": "আইবিউপ্রোফেন",

"Naproxen": "ন্যাপ্রক্সেন",
"naproxen": "ন্যাপ্রক্সেন",

"Tranexamic": "ট্র্যানেক্সামিক",
"tranexamic": "ট্র্যানেক্সামিক",

"GnRH": "জি-এন-আর-এইচ",

"agonist": "অ্যাগোনিস্ট",
"Agonist": "অ্যাগোনিস্ট",

"ablation": "অ্যাবলেশন",
"Ablation": "অ্যাবলেশন",

"Acupuncture": "অ্যাকুপাংচার",
"acupuncture": "অ্যাকুপাংচার",

"Laparoscopy": "ল্যাপারোস্কোপি",
"laparoscopy": "ল্যাপারোস্কোপি",

"invasive": "ইনভেসিভ",
"Invasive": "ইনভেসিভ",

"Cognitive": "কগনিটিভ",
"cognitive": "কগনিটিভ",

"Behavioral": "বিহেভিয়ারাল",
"behavioral": "বিহেভিয়ারাল",

"physiotherapy": "ফিজিওথেরাপি",
"Physiotherapy": "ফিজিওথেরাপি",

"psychiatric": "সাইকিয়াট্রিক",
"Psychiatric": "সাইকিয়াট্রিক",

"gynecological": "গাইনেকোলজিক্যাল",
"Gynecological": "গাইনেকোলজিক্যাল",

"gynecologist": "গাইনেকোলজিস্ট",
"Gynecologist": "গাইনেকোলজিস্ট",

"specialist": "স্পেশালিস্ট",
"Specialist": "স্পেশালিস্ট",

"medication": "মেডিকেশন",
"Medication": "মেডিকেশন",

"contraceptive": "কন্ট্রাসেপটিভ",
"Contraceptive": "কন্ট্রাসেপটিভ",

"contraceptives": "কন্ট্রাসেপটিভস",
"Contraceptives": "কন্ট্রাসেপটিভস",

"supplement": "সাপ্লিমেন্ট",
"Supplement": "সাপ্লিমেন্ট",

"miscarriage": "মিসক্যারেজ",
"Miscarriage": "মিসক্যারেজ",

"recurrent": "রিকারেন্ট",
"Recurrent": "রিকারেন্ট",

"conventional": "কনভেনশনাল",
"Conventional": "কনভেনশনাল",

"prescribed": "প্রেসক্রাইবড",
"Prescribed": "প্রেসক্রাইবড",

"minimally": "মিনিমালি",
"Minimally": "মিনিমালি",

"specialized": "স্পেশালাইজড",
"Specialized": "স্পেশালাইজড",

"procedure": "প্রোসিজার",
"Procedure": "প্রোসিজার",

"surgical": "সার্জিক্যাল",
"Surgical": "সার্জিক্যাল",

"diagnosis": "ডায়াগনোসিস",
"Diagnosis": "ডায়াগনোসিস",

"diagnose": "ডায়াগনোজ",
"Diagnose": "ডায়াগনোজ",

"evaluation": "ইভ্যালুয়েশন",
"Evaluation": "ইভ্যালুয়েশন",

"treatment": "ট্রিটমেন্ট",
"Treatment": "ট্রিটমেন্ট",

"therapy": "থেরাপি",
"Therapy": "থেরাপি",

"inflammation": "ইনফ্লামেশন",
"Inflammation": "ইনফ্লামেশন",

"inflammatory": "ইনফ্লামেটরি",
"Inflammatory": "ইনফ্লামেটরি",

"Anti-inflammatory": "অ্যান্টি-ইনফ্লামেটরি",
"anti-inflammatory": "অ্যান্টি-ইনফ্লামেটরি",


# --- Lab & Tests ---
"fertility": "ফার্টিলিটি",
"Fertility": "ফার্টিলিটি",

"infertility": "ইনফার্টিলিটি",
"Infertility": "ইনফার্টিলিটি",

"sensitivity": "সেন্সিটিভিটি",
"Sensitivity": "সেন্সিটিভিটি",

"deficiency": "ডেফিশেন্সি",
"Deficiency": "ডেফিশেন্সি",

"defect": "ডিফেক্ট",
"Defect": "ডিফেক্ট",

"reserve": "রিজার্ভ",
"Reserve": "রিজার্ভ",

"benign": "বিনাইন",
"Benign": "বিনাইন",

"underlying": "আন্ডারলাইয়িং",
"Underlying": "আন্ডারলাইয়িং",

"untreated": "আনট্রিটেড",
"Untreated": "আনট্রিটেড",

"bacterial": "ব্যাকটেরিয়াল",
"Bacterial": "ব্যাকটেরিয়াল",

"bacteria": "ব্যাকটেরিয়া",
"Bacteria": "ব্যাকটেরিয়া",

"infection": "ইনফেকশন",
"Infection": "ইনফেকশন",

"STI": "এস-টি-আই",

"antibiotic": "অ্যান্টিবায়োটিক",
"Antibiotic": "অ্যান্টিবায়োটিক",

"timely": "টাইমলি",
"Timely": "টাইমলি",


# --- Hygiene & Lifestyle ---
"Biodegradable": "বায়োডিগ্রেডেবল",
"biodegradable": "বায়োডিগ্রেডেবল",

"microbiome": "মাইক্রোবায়োম",
"Microbiome": "মাইক্রোবায়োম",

"Lactobacillus": "ল্যাক্টোব্যাসিলাস",
"lactobacillus": "ল্যাক্টোব্যাসিলাস",

"Toxic": "টক্সিক",
"toxic": "টক্সিক",

"syndrome": "সিন্ড্রোম",
"Syndrome": "সিন্ড্রোম",

"tampon": "ট্যাম্পন",
"Tampon": "ট্যাম্পন",

"insertion": "ইনসার্শন",
"Insertion": "ইনসার্শন",

"absorbent": "অ্যাবজরবেন্ট",
"Absorbent": "অ্যাবজরবেন্ট",

"douching": "ডাউচিং",
"Douching": "ডাউচিং",

"scented": "সেন্টেড",
"Scented": "সেন্টেড",

"reusable": "রিইউজেবল",
"Reusable": "রিইউজেবল",

"sanitary": "স্যানিটারি",
"Sanitary": "স্যানিটারি",

"hygiene": "হাইজিন",
"Hygiene": "হাইজিন",

"syncing": "সিংকিং",
"Syncing": "সিংকিং",

"energetic": "এনার্জেটিক",
"Energetic": "এনার্জেটিক",

"flaxseed": "ফ্ল্যাক্সসিড",
"Flaxseed": "ফ্ল্যাক্সসিড",

"pumpkin": "পাম্পকিন",
"Pumpkin": "পাম্পকিন",

"sesame": "সেসামি",
"Sesame": "সেসামি",

"sunflower": "সানফ্লাওয়ার",
"Sunflower": "সানফ্লাওয়ার",

"Turmeric": "টারমেরিক",
"turmeric": "টারমেরিক",

"glycinate": "গ্লাইসিনেট",
"Glycinate": "গ্লাইসিনেট",

"citrate": "সাইট্রেট",
"Citrate": "সাইট্রেট",

"omega-3": "ওমেগা-থ্রি",
"Omega-3": "ওমেগা-থ্রি",

"reproductive": "রিপ্রোডাক্টিভ",
"Reproductive": "রিপ্রোডাক্টিভ",

"intercourse": "ইন্টারকোর্স",
"Intercourse": "ইন্টারকোর্স",

"anxiety": "অ্যাংজাইটি",
"Anxiety": "অ্যাংজাইটি",

"depression": "ডিপ্রেশন",
"Depression": "ডিপ্রেশন",

"chronic": "ক্রনিক",
"Chronic": "ক্রনিক",

"relaxation": "রিল্যাক্সেশন",
"Relaxation": "রিল্যাক্সেশন",

"techniques": "টেকনিক্স",
"Techniques": "টেকনিক্স",

"activities": "অ্যাক্টিভিটিজ",
"Activities": "অ্যাক্টিভিটিজ",

"management": "ম্যানেজমেন্ট",
"Management": "ম্যানেজমেন্ট",

"lifestyle": "লাইফস্টাইল",
"Lifestyle": "লাইফস্টাইল",

"pattern": "প্যাটার্ন",
"Pattern": "প্যাটার্ন",

"symptoms": "সিম্পটমস",
"Symptoms": "সিম্পটমস",

"record": "রেকর্ড",
"Record": "রেকর্ড",

"hydration": "হাইড্রেশন",
"Hydration": "হাইড্রেশন",

"materials": "ম্যাটেরিয়ালস",
"Materials": "ম্যাটেরিয়ালস",

"plant-based": "প্ল্যান্ট-বেসড",
"Plant-based": "প্ল্যান্ট-বেসড",

"plastic-based": "প্লাস্টিক-বেসড",
"Plastic-based": "প্লাস্টিক-বেসড",

"skin-friendly": "স্কিন-ফ্রেন্ডলি",
"Skin-friendly": "স্কিন-ফ্রেন্ডলি",

"harmful": "হার্মফুল",
"Harmful": "হার্মফুল",

"natural": "ন্যাচারাল",
"Natural": "ন্যাচারাল",

"protection": "প্রোটেকশন",
"Protection": "প্রোটেকশন",

"emergency": "ইমার্জেন্সি",
"Emergency": "ইমার্জেন্সি",

"tissue": "টিস্যু",
"Tissue": "টিস্যু",

"scar": "স্কার",
"Scar": "স্কার",

"muscle": "মাসল",
"Muscle": "মাসল",

"wall": "ওয়াল",
"Wall": "ওয়াল",

"lining": "লাইনিং",
"Lining": "লাইনিং",

"inner": "ইনার",
"Inner": "ইনার",

"layer": "লেয়ার",
"Layer": "লেয়ার",

"release": "রিলিজ",
"Release": "রিলিজ",

"phase": "ফেজ",
"Phase": "ফেজ",

"cycle": "সাইকেল",
"Cycle": "সাইকেল",

"ovulation": "ওভিউলেশন",
"Ovulation": "ওভিউলেশন",

"IUD": "আই-ইউ-ডি",

"CBT": "সি-বি-টি",

"TSS": "টি-এস-এস",

"PID": "পি-আই-ডি",

"POI": "পি-ও-আই",

"PMDD": "পি-এম-ডি-ডি",

"PCOS": "পি-সি-ও-এস",

"Clue": "ক্লু",
"Flo": "ফ্লো",

"app": "অ্যাপ",
"App": "অ্যাপ",

"data": "ডেটা",
"Data": "ডেটা",

"camera": "ক্যামেরা",
"Camera": "ক্যামেরা",


"অনিচ্ছাকৃতভাবে": "অ-নিচ্ছা-কৃত-ভা-বে",

"সংকুচিত": "সং-কু-চিত",

"অস্বাভাবিকভাবে": "অস-স্বা-ভা-বিক-ভা-বে",

"কার্যক্ষমতা": "কার-জো-ক্ষো-মো-তা",

"দীর্ঘস্থায়ী": "দির-ঘো-স্থা-য়ি",

"জ্বালাপোড়া": "জ্বা-লা-পো-ড়া",

"অনুভূত": "অ-নু-ভূত",

"উৎপাদন": "উৎ-পা-দন",

"প্রদাহ": "প্র-দাহ",

"প্রমাণিত": "প্র-মা-নিত",

"ডিম্বাশয়ের": "ডিম-বা-শয়-এর",

"গবেষণায়": "গো-বেষ-ণায়",

"তলপেটের": "তল-পে-টের",

"অপসারণের": "অপ-সা-রো-ণের",

"কষ্টকর": "কষ্ট-কর",

"অসম্ভব": "অ-সম-ভব",

"বিশেষত": "বি-শে-ষত",

"পেলভিক": "পেল-ভিক",

"স্পষ্ট": "এসপশট",

"দীর্ঘক্ষণ": "দির-ঘো-ক্ষণ",

"চিকিৎসায়": "চি-কিৎ-সায়",

"অভ্যাস": "অভ-ভাস",

"বিভিন্ন": "বি-ভিন্ন",

"পদ্ধতি": "পদ-ধো-তি",

"পরিবর্তনের": "পো-রি-বর্-তো-নের",

"বিশেষভাবে": "বি-শে-ষ-ভা-বে",

"স্বাভাবিকভাবে": "শা-ভা-বিক-ভা-বে",
}

BN_NUMBER_MAP = {
    "10": "দশ",
    "9": "নয়",
    "8": "আট",
    "7": "শাত",   
    "6": "ছয়",
    "5": "পাঁচ",
    "4": "চার",
    "3": "তিন",
    "2": "দুই",
    "1": "এক",
    "0": "শূন্য",
}

def convert_digits_to_bangla(text):
    for digit in sorted(BN_NUMBER_MAP.keys(), key=len, reverse=True):
        text = re.sub(
            rf'(?<!\d){digit}(?!\d)',
            BN_NUMBER_MAP[digit],
            text
        )
    return text

def fix_ta_attachment(text):

    # Digit + টা → 6টা
    text = re.sub(r'(\d+)\s+টা', r'\1টা', text)

    # Bangla number word + টা → ছয়টা
    text = re.sub(
        r'(এক|দুই|তিন|চার|পাঁচ|ছয়|শাত|আট|নয়|দশ)\s+টা',
        r'\1টা',
        text
    )

    return text


ACRONYM_RE = re.compile(r"\b[A-Z]{2,6}\b")

ACRONYM_BN_LETTER = {
    "A":"এ","B":"বি","C":"সি","D":"ডি","E":"ই","F":"এফ",
    "G":"জি","H":"এইচ","I":"আই","J":"জে","K":"কে","L":"এল",
    "M":"এম","N":"এন","O":"ও","P":"পি","Q":"কিউ","R":"আর",
    "S":"এস","T":"টি","U":"ইউ","V":"ভি","W":"ডাব্লিউ",
    "X":"এক্স","Y":"ওয়াই","Z":"জেড",
}

def spell_acronyms(text):
    def repl(match):
        token = match.group(0)
        return " ".join(ACRONYM_BN_LETTER[ch] for ch in token)
    return ACRONYM_RE.sub(repl, text)


def apply_pronunciation_mapping(text):

    sorted_keys = sorted(PRONUNCIATION_MAP.keys(), key=len, reverse=True)

    for eng in sorted_keys:
        pattern = re.compile(
            r'(?<![A-Za-z])' + re.escape(eng) + r'(?![A-Za-z])',
            flags=re.IGNORECASE
        )
        text = pattern.sub(PRONUNCIATION_MAP[eng], text)

    return text


BANGLA_PRON_FIX = {
    "মাসিক": "মাশিক",
    "সমস্যা": "শমোস্সা",
    "সমাধান": "শমাধান",
    "সমৃদ্ধ": "শোম্ব্রিদ্ধ",
    "স্বাস্থ্য": "শাস্থ্য",
    "সঠিক": "শঠিক",
    "সাধারণ": "শাধারণ",
    "সেটা": "শেটা",
    "সেইটা": "শেইটা",
    "সময়": "শময়",
    "সকাল": "শকাল",
    "সচেতন": "শচেতন",
    "ছোট": "ছোটো",
    "ছোটও": "ছোটো",
     "ছয়টা": "ছয়টা",
    "ছয় টা": "ছয়টা",
    "সকল": "শকল",
    "অন্তর্বাস": "অন্তরবাশ",
    "সুরক্ষা": "শুরোক্খা",
     "সমস্যা": "শমোস্সা",
     "মাস": "মাশ",
    "সাড়ে": "শাড়ে",
    "প্রয়োজন": "প্রোয়োজন",
    "প্রয়োজন": "প্রোয়োজন",

    "শেয়ার": "শেয়ার",
    "শেয়ার": "শেয়ার",

    "সমস্যা": "শমোস্সা",
    "সমস্যার": "শমোস্সার",

    "স্বাভাবিক": "শাভাবিক",

    "দুর্বলতা": "দুর্বলতা",
    "body": "বডি",
    "sign": "সাইন",
    "signs": "সাইনস",

    "relaxation": "রিল্যাক্সেশন",
    "technique": "টেকনিক",
    "tired": "টাইয়ার্ড",
    "untreated": "আনট্রিটেড",
    "chronic": "ক্রনিক",
    "natural": "ন্যাচারাল",
    "usual": "ইউজুয়াল",
    "unusual": "আনইউজুয়াল",
    "positive": "পজিটিভ",
    "negative": "নেগেটিভ",
    "severe": "সিভিয়ার",
    "bladder": "ব্লাডার",
    "relaxation technique": "রিল্যাক্সেশন টেকনিক",

}

def apply_bn_pron_fix(text):
    for k, v in BANGLA_PRON_FIX.items():
        text = text.replace(k, v)
    return text


def normalize_for_tts(raw_text: str) -> str:

    t = str(raw_text)

   
    t = fix_ta_attachment(t)

    
    t = convert_digits_to_bangla(t)

   
    t = spell_acronyms(t)

   
    t = apply_pronunciation_mapping(t)

   
    t = apply_bn_pron_fix(t)

    return t


def main():
    import argparse, csv
    ap = argparse.ArgumentParser(description="Phonetic normalization for code-mixed Bangla TTS")
    ap.add_argument("text", nargs="?", help="a single sentence to normalize")
    ap.add_argument("--csv", help="CSV with a raw_text column; writes a tts_text column")
    ap.add_argument("--out", help="output CSV (default: overwrite tts_text in --csv copy *_normalized.csv)")
    ap.add_argument("--check", action="store_true", help="only verify the CSV's existing tts_text column")
    a = ap.parse_args()
    if a.text:
        print(normalize_for_tts(a.text)); return
    if not a.csv:
        ap.error("give a sentence or --csv")
    rows = list(csv.DictReader(open(a.csv, encoding="utf-8-sig")))
    if a.check:
        ok = sum(normalize_for_tts(r["raw_text"]) == r.get("tts_text") for r in rows)
        print(f"{ok}/{len(rows)} rows reproduce tts_text"); return
    for r in rows:
        r["tts_text"] = normalize_for_tts(r["raw_text"])
    out = a.out or a.csv.replace(".csv", "_normalized.csv")
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"wrote {len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()

"""
AgriBrain

Main system features:
- AgriBrain FAISS knowledge index
- Conversational memory
- Greeting / help / off-topic handling
- Crop-specific guidance
- Query rewriting using session context
- Retrieval + generation pipeline
- Cleaner response output
"""

import re
import pickle
import faiss
import torch

from difflib import SequenceMatcher
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM


# File paths and model names
INDEX_PATH = "agri_index.index"
DOCS_PATH = "agri_docs.pkl"

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
EMBED_MODEL = "all-MiniLM-L6-v2"

# Runtime configuration

TOP_K = 4                  # number of retrieved chunks
MAX_HISTORY = 4            # recent turns kept in prompt
MAX_NEW_TOK = 180          # response token limit
RELEVANCE_DIST = 1.6       # higher distance = weaker retrieval
MIN_AGRI_SCORE = 1         # minimum agri keyword hits

# Supported crops
CROPS = [
    # Cereals
    "rice", "paddy", "wheat", "maize", "corn", "barley",
    "sorghum", "jowar", "bajra", "ragi", "oat",

    # Pulses
    "chickpea", "gram", "lentil", "moong", "arhar",
    "tur", "pigeon pea", "black gram", "urad",
    "horse gram", "cowpea", "rajma",

    # Vegetables
    "tomato", "potato", "onion", "garlic", "chilli",
    "pepper", "brinjal", "eggplant", "cabbage",
    "cauliflower", "spinach", "okra", "ladyfinger",
    "cucumber", "pumpkin", "carrot", "radish",
    "beetroot", "pea", "capsicum", "sweet potato",

    # Fruits
    "mango", "banana", "papaya", "guava", "lemon",
    "orange", "grapes", "pomegranate", "apple",
    "pear", "jackfruit", "coconut", "pineapple",
    "litchi", "sapota", "chiku",

    # Cash crops
    "sugarcane", "cotton", "jute", "tobacco",
    "tea", "coffee", "rubber",

    # Oilseeds
    "soybean", "groundnut", "sunflower",
    "mustard", "sesame", "castor",

    # Spices
    "turmeric", "ginger", "cardamom", "coriander",
    "cumin", "fenugreek", "black pepper",

    # Trees / plantation
    "neem", "teak", "bamboo", "moringa",
    "drumstick", "tamarind", "amla",

    # Flowers
    "rose", "marigold", "jasmine", "chrysanthemum",
]

# Growth stages and seasons
GROWTH_STAGES = [
    "seedling", "germination", "vegetative",
    "flowering", "fruiting", "tillering",
    "heading", "ripening", "maturity",
    "harvesting", "nursery", "transplanting"
]

SEASONS = [
    "kharif", "rabi", "zaid",
    "summer", "winter", "monsoon"
]

# Agriculture-related keywords
# Used to detect if query belongs to farming domain
AGRI_KEYWORDS = set(
    CROPS + GROWTH_STAGES + SEASONS + [
        "farm", "farmer", "farming", "field", "crop",
        "plant", "soil", "seed", "fertilizer",
        "fertiliser", "pesticide", "weed",
        "disease", "pest", "irrigation",
        "harvest", "yield", "sow",
        "cultivate", "manure", "compost",
        "npk", "urea", "dap", "spray",
        "drip", "sprinkler", "rot",
        "wilt", "rust", "aphid", "mite",
        "borer", "nutrient", "deficiency",
        "ph", "organic", "hybrid",
        "nitrogen", "phosphorus", "potassium"
    ]
)

# Query intent keywords
ISSUE_KEYWORDS = {
    "disease": [
        "yellow", "spot", "blight", "rust", "rot",
        "wilt", "curl", "mosaic", "burn"
    ],
    "pest": [
        "insect", "aphid", "whitefly", "mite",
        "borer", "worm", "mealybug"
    ],
    "nutrient": [
        "fertilizer", "urea", "dap", "npk",
        "deficiency", "zinc", "iron"
    ],
    "irrigation": [
        "water", "irrigation", "drip",
        "sprinkler", "drought", "waterlog"
    ],
    "harvest": [
        "harvest", "yield", "storage"
    ],
    "soil": [
        "soil", "ph", "clay", "loam", "salinity"
    ],
    "seed": [
        "seed", "sowing", "nursery",
        "spacing", "seedling"
    ],
    "cultivation": [
        "how to grow", "cultivation",
        "how to plant", "guide"
    ],
}

# Clearly unrelated topic
OFF_TOPIC_BLACKLIST = [
    "whatsapp", "instagram", "facebook",
    "movie", "song", "football",
    "bitcoin", "crypto", "stock market",
    "java", "python language",
    "dating", "recipe", "travel"
]

# Greeting responses
# Rotated to avoid repetition
GREETING_POOL = [
    "Hello! I'm AgriBrain, your agricultural assistant. Which crop are you growing, and what problem are you facing?",
    "Hi there! Tell me your crop and the issue you're seeing.",
    "Hey! Which crop are you working with today, and how can I help?",
    "Namaste! Share your crop name and problem.",
    "Good to see you! What farming challenge can I help solve today?"
]

greeting_index = 0


def next_greeting(crop=None):
    """Return rotating greeting message."""
    global greeting_index

    if crop:
        return f"Welcome back! We were discussing {crop}. What would you like to know now?"

    msg = GREETING_POOL[greeting_index % len(GREETING_POOL)]
    greeting_index += 1
    return msg


# Crop category display
CROP_CATEGORIES = {
    "Cereals": ["rice", "wheat", "maize", "jowar"],
    "Pulses": ["chickpea", "lentil", "moong"],
    "Vegetables": ["tomato", "potato", "onion", "okra"],
    "Fruits": ["mango", "banana", "guava", "grapes"],
    "Cash Crops": ["cotton", "sugarcane", "tea"],
    "Oilseeds": ["soybean", "groundnut", "mustard"],
    "Trees": ["neem", "moringa", "teak"],
    "Flowers": ["rose", "marigold", "jasmine"],
}


def crop_list_reply():
    """Return supported crop list."""
    lines = ["Here are the crops I can help you with:\n"]

    for category, items in CROP_CATEGORIES.items():
        lines.append(f"{category}: {', '.join(items)}")

    lines.append("\nJust mention your crop and describe the problem.")
    return "\n".join(lines)


# Load models and index
print("=" * 60)
print("  AgriBrain  — Loading ...")
print("=" * 60)

embedder = SentenceTransformer(EMBED_MODEL)
index = faiss.read_index(INDEX_PATH)

with open(DOCS_PATH, "rb") as f:
    docs = pickle.load(f)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float32,
    device_map="auto"
)

model.eval()

print(" knowledge loaded.\n")

# Conversation memory
state = {
    "crop": None,
    "stage": None,
    "issue": None,
    "issue_type": None,
    "season": None,
    "history": [],
    "last_intent": None
}


def reset_state():
    """Clear active conversation memory."""
    for key in state:
        state[key] = [] if key == "history" else None


# Text helpers
def clean(text):
    """Basic text cleanup."""
    text = re.sub(r"#\S+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalise(text):
    """Lowercase and remove punctuation."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def trim_to_last_sentence(text):
    """Trim output at final complete sentence."""
    for pos in reversed([m.start() for m in re.finditer(r"[.!?]", text)]):
        candidate = text[:pos + 1].strip()
        if len(candidate) > 40:
            return candidate
    return text.strip()


def strip_prompt_echo(text, marker="Answer:"):
    """Remove prompt remnants from generated text."""
    if marker in text:
        return text.split(marker)[-1].strip()
    return text.strip()


# Detection helpers
def detect_crop(text):
    low = text.lower()
    for crop in CROPS:
        if re.search(r"\b" + re.escape(crop) + r"\b", low):
            return crop
    return None


def detect_stage(text):
    low = text.lower()
    for stage in GROWTH_STAGES:
        if stage in low:
            return stage
    return None


def detect_season(text):
    low = text.lower()
    for season in SEASONS:
        if season in low:
            return season
    return None


def detect_issue_type(text):
    low = text.lower()

    for issue_type, words in ISSUE_KEYWORDS.items():
        for word in words:
            if word in low:
                return issue_type

    return None


def classify_intent(text):
    issue = detect_issue_type(text)
    return issue if issue else "general"


def agri_score(text):
    low = text.lower()
    score = 0

    for word in AGRI_KEYWORDS:
        if word in low:
            score += 1

    return score


# Greeting / help / off-topic checks
def is_greeting(text):
    norm = normalise(text)

    common = [
        "hi", "hello", "hey", "wassup",
        "how are you", "good morning"
    ]

    if norm in common:
        return True

    for g in common:
        if SequenceMatcher(None, norm, g).ratio() >= 0.72:
            return True

    return False


def is_help_query(text):
    if detect_crop(text):
        return False

    norm = normalise(text)

    help_queries = [
        "help",
        "what can you do",
        "how can you help me",
        "your features"
    ]

    return norm in help_queries


def is_crop_only(text):
    crop = detect_crop(text)
    issue = detect_issue_type(text)

    if crop and not issue and len(text.split()) <= 10:
        return True

    return False


def is_off_topic(text):
    low = text.lower()

    if any(word in low for word in OFF_TOPIC_BLACKLIST):
        return True

    if detect_crop(text):
        return False

    if state["crop"]:
        return False

    return agri_score(text) < MIN_AGRI_SCORE


# Query rewriting using memory
def rewrite_query(query):
    crop = state["crop"]

    if crop and crop not in query.lower():
        return crop + " " + query

    return query


# Retrieval
def retrieve(query):
    vec = embedder.encode([query], normalize_embeddings=True)
    D, I = index.search(vec, TOP_K)

    chunks = []

    for idx in I[0]:
        if 0 <= idx < len(docs):
            text = clean(docs[idx])
            if len(text) > 80:
                chunks.append(text[:650])

    context = "\n\n---\n\n".join(chunks)
    avg_dist = float(D[0].mean()) if len(D[0]) else 999.0

    return context, avg_dist


# Prompt creation
def build_prompt(question, context, intent):
    crop = state["crop"]

    session_info = f"Crop: {crop}" if crop else ""

    return f"""
You are AgriBrain, a trusted farming assistant.

Answer only agriculture-related questions.

{session_info}

Knowledge:
{context}

Question: {question}

Give a practical answer in simple farmer-friendly English.

Answer:
"""


# Generate answer
def generate(prompt):
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=2048
    ).to(model.device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOK,
            do_sample=False,
            repetition_penalty=1.15,
            no_repeat_ngram_size=4,
            pad_token_id=tokenizer.eos_token_id
        )

    text = tokenizer.decode(output[0], skip_special_tokens=True)
    text = strip_prompt_echo(text)
    text = clean(text)
    text = trim_to_last_sentence(text)

    return text[:1200]


# Controller (fast non-LLM replies)
HELP_TEXT = """
I can help with:
• Crop disease and pest control
• Fertilizer schedules
• Irrigation advice
• Soil health
• Cultivation guides
• Yield improvement

Type 'crops' to see supported crops.
"""

OFF_TOPIC_REPLY = (
    "I specialise only in agriculture and farming topics. "
    "Please ask about crops, pests, fertilizer, irrigation, or cultivation."
)


def handle_controller(query):
    low = query.lower().strip()

    if low in {"quit", "exit", "q"}:
        return "EXIT"

    if low in {"reset", "clear"}:
        reset_state()
        return "Memory cleared."

    if low == "crops":
        return crop_list_reply()

    if is_greeting(query):
        return next_greeting(state["crop"])

    if is_help_query(query):
        return HELP_TEXT

    if is_crop_only(query):
        crop = detect_crop(query)
        state["crop"] = crop

        return (
            f"I can help with {crop}. "
            "What issue are you facing?"
        )

    if is_off_topic(query):
        return OFF_TOPIC_REPLY

    return None


# Update conversation state
def update_state(query):
    crop = detect_crop(query)
    stage = detect_stage(query)
    season = detect_season(query)
    issue = detect_issue_type(query)

    if crop:
        state["crop"] = crop

    if stage:
        state["stage"] = stage

    if season:
        state["season"] = season

    if issue:
        state["issue_type"] = issue
        state["issue"] = query[:120]

    state["last_intent"] = classify_intent(query)


# Full answer pipeline
def answer_agri(query):
    update_state(query)

    search_query = rewrite_query(query)

    context, dist = retrieve(search_query)

    weak_match = dist > RELEVANCE_DIST or len(context) < 80

    if weak_match and not state["crop"]:
        return (
            "Please tell me your crop name and exact issue. "
            "Example: Tomato leaves turning yellow."
        )

    prompt = build_prompt(query, context, state["last_intent"])
    response = generate(prompt)

    state["history"].append({"role": "user", "text": query})
    state["history"].append({"role": "bot", "text": response})

    return response


# Main chat loop
def main():
    print("=" * 60)
    print("  AgriBrain  — Agricultural Assistant")
    print("  'help'  -> capabilities")
    print("  'crops' -> crop list")
    print("  'reset' -> clear memory")
    print("  'quit'  -> exit")
    print("=" * 60)
    print()

    while True:
        try:
            query = input("You: ").strip()

        except (EOFError, KeyboardInterrupt):
            print("\nAgriBrain: Session ended.\n")
            break

        if not query:
            continue

        control = handle_controller(query)

        if control == "EXIT":
            print("\nAgriBrain: Session closed. Happy farming!\n")
            break

        if control is not None:
            print(f"\nAgriBrain: {control}\n")
            continue

        response = answer_agri(query)
        print(f"\nAgriBrain: {response}\n")


if __name__ == "__main__":
    main()

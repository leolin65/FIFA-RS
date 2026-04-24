BASE_PATH = f"C:\dataset\LEVIR"



DATA_PATH = {

    "LEVIR": f"C:\dataset\LEVIR",
    "WHU3": f"C:\dataset\WHU3",

}

CLASS_NAMES = {


    "LEVIR": ["building_change"],
    "WHU3": ["building_change"],


}
DOMAINS = {

    "LEVIR": "Industrial",
    "WHU3": "Industrial",

}
REAL_NAMES = {
    
    "LEVIR": {"building_change": "buildings in satellite imagery"},
    "WHU3": {"building_change": "buildings in satellite imagery"},
    

}

PROMPTS = {
    "prompt_normal": [
        "{}",
        "unchanged {}",
        "no change in {}",
    ],
    "prompt_abnormal": [
        "changed {}",
        "newly built {}",
        "demolished {}",
        "construction change in {}",
        "building change in {}",
    ],
    "prompt_templates": [
        "{}.",
        "a satellite image of {}.",
    ],
}

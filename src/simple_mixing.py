import yaml
from pathlib import Path
import random
import mixing_utils as mu
import numpy as np
from token_counting import count_tokens_with_cache
from recepie_builder import get_scaled_tokens, TRAIN_TOKS_1B_5XC
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

TRILLION = 1_000_000_000_000

ALL_DRESSED_S3_PATH = "s3://ai2-llm/preprocessed/cc_all_dressed/all_dressed_v3/dclm_plus2_vigilantes/allenai/dolma2-tokenizer"

BASE_COOKBOOK_DIR = Path('/Users/dhei/olmo/olmo-cookbook/src/cookbook/recipes/olmo3/quality_upsampling')

# https://github.com/allenai/olmo-cookbook/blob/2a2c87332469d5c581e04702b6db421ea0496639/src/cookbook/recipes/olmo3/baselines/dolma2.yaml

# https://github.com/allenai/olmo-cookbook/blob/mayeec/core-2-test-2/src/cookbook/recipes/olmo3-ablations/dclm-log-linear-full-eval-constrain-obj-pareto-with-predicted-scores-repetition-3.yaml
REAL_EXAMPLE_PSTAR = {
    "adult_content": 0.001144117810399051,
    "art_and_design": 0.01249707367344882,
    "crime_and_law": 0.02923482987563418,
    "education_and_jobs": 0.042876790729263314,
    "electronics_and_hardware": 0.03452411494012139,
    "entertainment": 0.09598475243055875,
    "fashion_and_beauty": 0.00012733666316416182,
    "finance_and_business": 0.04067027113145341,
    "food_and_dining": 0.014086159108083668,
    "games": 0.06891284699600658,
    "health": 0.09942183338931967,
    "history_and_geography": 0.027098556464741227,
    "home_and_hobbies": 0.009226467887549798,
    "industrial": 0.015745768366251897,
    "literature": 0.0682512927464629,
    "politics": 0.02170366281584968,
    "religion": 0.019765203386769094,
    "science_math_and_technology": 0.2102541083699082,
    "social_life": 0.00464628155954837,
    "software": 0.04733898713026143,
    "software_development": 0.11142142430705981,
    "sports_and_fitness": 0.013072140601763493,
    "transportation": 0.009798609444870071,
    "travel_and_tourism": 0.002197370171511048,
}

NATURAL_DISTRIBUTION = {
    "adult_content": 0.00801520577194123,
    "art_and_design": 0.01689730243244674,
    "crime_and_law": 0.023435852580466127,
    "education_and_jobs": 0.03944795641101252,
    "electronics_and_hardware": 0.020510420467823778,
    "entertainment": 0.060810312657858336,
    "fashion_and_beauty": 0.02318960802868679,
    "finance_and_business": 0.08458161364904346,
    "food_and_dining": 0.02683989131296594,
    "games": 0.03273793014869556,
    "health": 0.06543571869747093,
    "history_and_geography": 0.018173048724930262,
    "home_and_hobbies": 0.06224424506580932,
    "industrial": 0.013148919526311498,
    "literature": 0.03451083372486247,
    "politics": 0.06829529670499335,
    "religion": 0.03066103764807235,
    "science_math_and_technology": 0.045859773809316176,
    "social_life": 0.034813490870036094,
    "software": 0.02153954019964144,
    "software_development": 0.01853814896697505,
    "sports_and_fitness": 0.05445042035577466,
    "transportation": 0.02107061430315669,
    "travel_and_tourism": 0.03242455922239303,
}

# Rescale NATURAL_DISTRIBUTION to sum to 1 (matches REAL_EXAMPLE_PSTAR)
natural_sum = sum(NATURAL_DISTRIBUTION.values())
NATURAL_DISTRIBUTION = {k: v / natural_sum for k, v in NATURAL_DISTRIBUTION.items()}

N_tv = {
    ("adult_content", "vigintile_0007"): 8031218338,
    ("adult_content", "vigintile_0008"): 2962741897,
    ("adult_content", "vigintile_0009"): 3865581774,
    ("adult_content", "vigintile_0010"): 5135190539,
    ("adult_content", "vigintile_0011"): 4612895098,
    ("adult_content", "vigintile_0012"): 4946276929,
    ("adult_content", "vigintile_0013"): 5545239661,
    ("adult_content", "vigintile_0014"): 6014152631,
    ("adult_content", "vigintile_0015"): 7049993020,
    ("adult_content", "vigintile_0016"): 8840820012,
    ("adult_content", "vigintile_0017"): 10167381913,
    ("adult_content", "vigintile_0018"): 8416126265,
    ("adult_content", "vigintile_0020"): 473215726,
    ("art_and_design", "vigintile_0005"): 22046184520,
    ("art_and_design", "vigintile_0006"): 5762210914,
    ("art_and_design", "vigintile_0007"): 5649853338,
    ("art_and_design", "vigintile_0008"): 6070539979,
    ("art_and_design", "vigintile_0009"): 6638582223,
    ("art_and_design", "vigintile_0010"): 7345681849,
    ("art_and_design", "vigintile_0011"): 8118233360,
    ("art_and_design", "vigintile_0012"): 8954555996,
    ("art_and_design", "vigintile_0013"): 9972122790,
    ("art_and_design", "vigintile_0014"): 11281925058,
    ("art_and_design", "vigintile_0015"): 12284382349,
    ("art_and_design", "vigintile_0016"): 13484535119,
    ("art_and_design", "vigintile_0017"): 14729909822,
    ("art_and_design", "vigintile_0018"): 15979920778,
    ("art_and_design", "vigintile_0020"): 12029448854,
    ("crime_and_law", "vigintile_0002"): 12490454758,
    ("crime_and_law", "vigintile_0003"): 6299869272,
    ("crime_and_law", "vigintile_0004"): 6776857452,
    ("crime_and_law", "vigintile_0005"): 7393433378,
    ("crime_and_law", "vigintile_0006"): 7993664413,
    ("crime_and_law", "vigintile_0007"): 8647126001,
    ("crime_and_law", "vigintile_0008"): 9222993280,
    ("crime_and_law", "vigintile_0009"): 10003160467,
    ("crime_and_law", "vigintile_0010"): 10838682595,
    ("crime_and_law", "vigintile_0011"): 11656863240,
    ("crime_and_law", "vigintile_0012"): 12602894605,
    ("crime_and_law", "vigintile_0013"): 13677034308,
    ("crime_and_law", "vigintile_0014"): 14758515214,
    ("crime_and_law", "vigintile_0015"): 16095245793,
    ("crime_and_law", "vigintile_0016"): 17729610178,
    ("crime_and_law", "vigintile_0017"): 19181366818,
    ("crime_and_law", "vigintile_0018"): 20388838914,
    ("crime_and_law", "vigintile_0020"): 16639487290,
    ("education_and_jobs", "vigintile_0003"): 32192850083,
    ("education_and_jobs", "vigintile_0004"): 13659841143,
    ("education_and_jobs", "vigintile_0005"): 14043403865,
    ("education_and_jobs", "vigintile_0006"): 14666109332,
    ("education_and_jobs", "vigintile_0007"): 15301984472,
    ("education_and_jobs", "vigintile_0008"): 16013777566,
    ("education_and_jobs", "vigintile_0009"): 17076572683,
    ("education_and_jobs", "vigintile_0010"): 18358500981,
    ("education_and_jobs", "vigintile_0011"): 19743346094,
    ("education_and_jobs", "vigintile_0012"): 21330590089,
    ("education_and_jobs", "vigintile_0013"): 23435176861,
    ("education_and_jobs", "vigintile_0014"): 25401855598,
    ("education_and_jobs", "vigintile_0015"): 27766060178,
    ("education_and_jobs", "vigintile_0016"): 29407506328,
    ("education_and_jobs", "vigintile_0017"): 30132070556,
    ("education_and_jobs", "vigintile_0018"): 30674430268,
    ("education_and_jobs", "vigintile_0020"): 25139957209,
    ("electronics_and_hardware", "vigintile_0005"): 29947338280,
    ("electronics_and_hardware", "vigintile_0006"): 7194582422,
    ("electronics_and_hardware", "vigintile_0007"): 7849487107,
    ("electronics_and_hardware", "vigintile_0008"): 8340643658,
    ("electronics_and_hardware", "vigintile_0009"): 8809777692,
    ("electronics_and_hardware", "vigintile_0010"): 9489370486,
    ("electronics_and_hardware", "vigintile_0011"): 10168974894,
    ("electronics_and_hardware", "vigintile_0012"): 10990904055,
    ("electronics_and_hardware", "vigintile_0013"): 11853875453,
    ("electronics_and_hardware", "vigintile_0014"): 13066419857,
    ("electronics_and_hardware", "vigintile_0015"): 14391838852,
    ("electronics_and_hardware", "vigintile_0016"): 15885892830,
    ("electronics_and_hardware", "vigintile_0017"): 16529284755,
    ("electronics_and_hardware", "vigintile_0018"): 16540543627,
    ("electronics_and_hardware", "vigintile_0020"): 13576079383,
    ("entertainment", "vigintile_0005"): 66232342761,
    ("entertainment", "vigintile_0006"): 19744707598,
    ("entertainment", "vigintile_0007"): 20595306237,
    ("entertainment", "vigintile_0008"): 22552475999,
    ("entertainment", "vigintile_0009"): 24516213634,
    ("entertainment", "vigintile_0010"): 27049648105,
    ("entertainment", "vigintile_0011"): 29725649436,
    ("entertainment", "vigintile_0012"): 32803058649,
    ("entertainment", "vigintile_0013"): 36522167493,
    ("entertainment", "vigintile_0014"): 40302926472,
    ("entertainment", "vigintile_0015"): 44755695976,
    ("entertainment", "vigintile_0016"): 49562756563,
    ("entertainment", "vigintile_0017"): 53472785413,
    ("entertainment", "vigintile_0018"): 56970036406,
    ("entertainment", "vigintile_0020"): 52257777741,
    ("fashion_and_beauty", "vigintile_0006"): 39347943967,
    ("fashion_and_beauty", "vigintile_0007"): 8579088047,
    ("fashion_and_beauty", "vigintile_0008"): 8324248697,
    ("fashion_and_beauty", "vigintile_0009"): 8969754125,
    ("fashion_and_beauty", "vigintile_0010"): 9759423358,
    ("fashion_and_beauty", "vigintile_0011"): 10693252393,
    ("fashion_and_beauty", "vigintile_0012"): 11752695932,
    ("fashion_and_beauty", "vigintile_0013"): 13102614693,
    ("fashion_and_beauty", "vigintile_0014"): 14444759945,
    ("fashion_and_beauty", "vigintile_0015"): 16417162444,
    ("fashion_and_beauty", "vigintile_0016"): 19164817226,
    ("fashion_and_beauty", "vigintile_0017"): 22336992491,
    ("fashion_and_beauty", "vigintile_0018"): 20644622058,
    ("fashion_and_beauty", "vigintile_0020"): 16521968378,
    ("finance_and_business", "vigintile_0002"): 41436995430,
    ("finance_and_business", "vigintile_0003"): 23233346970,
    ("finance_and_business", "vigintile_0004"): 24890468030,
    ("finance_and_business", "vigintile_0005"): 27708316823,
    ("finance_and_business", "vigintile_0006"): 30799390236,
    ("finance_and_business", "vigintile_0007"): 34080143094,
    ("finance_and_business", "vigintile_0008"): 37031597110,
    ("finance_and_business", "vigintile_0009"): 39498707089,
    ("finance_and_business", "vigintile_0010"): 42705019096,
    ("finance_and_business", "vigintile_0011"): 46081956030,
    ("finance_and_business", "vigintile_0012"): 49981537073,
    ("finance_and_business", "vigintile_0013"): 55134588161,
    ("finance_and_business", "vigintile_0014"): 57294232493,
    ("finance_and_business", "vigintile_0015"): 60677659819,
    ("finance_and_business", "vigintile_0016"): 62357021813,
    ("finance_and_business", "vigintile_0017"): 61290421569,
    ("finance_and_business", "vigintile_0018"): 58245490420,
    ("finance_and_business", "vigintile_0020"): 50196015439,
    ("food_and_dining", "vigintile_0004"): 31902549054,
    ("food_and_dining", "vigintile_0005"): 9746772600,
    ("food_and_dining", "vigintile_0006"): 9885065187,
    ("food_and_dining", "vigintile_0007"): 10106507993,
    ("food_and_dining", "vigintile_0008"): 10734551694,
    ("food_and_dining", "vigintile_0009"): 11525978135,
    ("food_and_dining", "vigintile_0010"): 12445939544,
    ("food_and_dining", "vigintile_0011"): 13455153474,
    ("food_and_dining", "vigintile_0012"): 14667458895,
    ("food_and_dining", "vigintile_0013"): 16213764471,
    ("food_and_dining", "vigintile_0014"): 17827324902,
    ("food_and_dining", "vigintile_0015"): 19549385162,
    ("food_and_dining", "vigintile_0016"): 20667843803,
    ("food_and_dining", "vigintile_0017"): 20983422483,
    ("food_and_dining", "vigintile_0018"): 19262980101,
    ("food_and_dining", "vigintile_0020"): 15724254785,
    ("games", "vigintile_0004"): 26612546729,
    ("games", "vigintile_0005"): 9494943750,
    ("games", "vigintile_0006"): 9883553475,
    ("games", "vigintile_0007"): 11268478727,
    ("games", "vigintile_0008"): 12877819231,
    ("games", "vigintile_0009"): 14403044003,
    ("games", "vigintile_0010"): 15891800763,
    ("games", "vigintile_0011"): 17389461248,
    ("games", "vigintile_0012"): 19203208892,
    ("games", "vigintile_0013"): 20823110574,
    ("games", "vigintile_0014"): 22277487856,
    ("games", "vigintile_0015"): 23609690971,
    ("games", "vigintile_0016"): 24959991512,
    ("games", "vigintile_0017"): 26808175984,
    ("games", "vigintile_0018"): 29318699893,
    ("games", "vigintile_0020"): 25846774561,
    ("health", "vigintile_0002"): 31618717232,
    ("health", "vigintile_0003"): 15817979324,
    ("health", "vigintile_0004"): 17476234097,
    ("health", "vigintile_0005"): 19733276673,
    ("health", "vigintile_0006"): 22125195219,
    ("health", "vigintile_0007"): 23946763046,
    ("health", "vigintile_0008"): 25975346373,
    ("health", "vigintile_0009"): 28617953907,
    ("health", "vigintile_0010"): 30959244899,
    ("health", "vigintile_0011"): 34128272959,
    ("health", "vigintile_0012"): 37335227751,
    ("health", "vigintile_0013"): 41009909158,
    ("health", "vigintile_0014"): 44867296996,
    ("health", "vigintile_0015"): 47630945707,
    ("health", "vigintile_0016"): 51028310085,
    ("health", "vigintile_0017"): 53831992454,
    ("health", "vigintile_0018"): 54393010417,
    ("health", "vigintile_0020"): 40460973631,
    ("history_and_geography", "vigintile_0004"): 11805416217,
    ("history_and_geography", "vigintile_0005"): 3945319647,
    ("history_and_geography", "vigintile_0006"): 4304873257,
    ("history_and_geography", "vigintile_0007"): 4874495693,
    ("history_and_geography", "vigintile_0008"): 5612677817,
    ("history_and_geography", "vigintile_0009"): 6572585305,
    ("history_and_geography", "vigintile_0010"): 7666615329,
    ("history_and_geography", "vigintile_0011"): 8652112973,
    ("history_and_geography", "vigintile_0012"): 9845036120,
    ("history_and_geography", "vigintile_0013"): 11396486280,
    ("history_and_geography", "vigintile_0014"): 13138996938,
    ("history_and_geography", "vigintile_0015"): 14932126460,
    ("history_and_geography", "vigintile_0016"): 16995387746,
    ("history_and_geography", "vigintile_0017"): 19464671142,
    ("history_and_geography", "vigintile_0018"): 20078529628,
    ("history_and_geography", "vigintile_0020"): 13169036571,
    ("home_and_hobbies", "vigintile_0005"): 89250554367,
    ("home_and_hobbies", "vigintile_0006"): 21501293512,
    ("home_and_hobbies", "vigintile_0007"): 21760956360,
    ("home_and_hobbies", "vigintile_0008"): 22703027029,
    ("home_and_hobbies", "vigintile_0009"): 24283435815,
    ("home_and_hobbies", "vigintile_0010"): 26164277297,
    ("home_and_hobbies", "vigintile_0011"): 28673359994,
    ("home_and_hobbies", "vigintile_0012"): 31467365752,
    ("home_and_hobbies", "vigintile_0013"): 35009026992,
    ("home_and_hobbies", "vigintile_0014"): 39063682347,
    ("home_and_hobbies", "vigintile_0015"): 44021200639,
    ("home_and_hobbies", "vigintile_0016"): 50696027466,
    ("home_and_hobbies", "vigintile_0017"): 56589375728,
    ("home_and_hobbies", "vigintile_0018"): 54816803152,
    ("home_and_hobbies", "vigintile_0020"): 44670559980,
    ("industrial", "vigintile_0003"): 10768641007,
    ("industrial", "vigintile_0004"): 5303367809,
    ("industrial", "vigintile_0005"): 4706078928,
    ("industrial", "vigintile_0006"): 4982709215,
    ("industrial", "vigintile_0007"): 5400088209,
    ("industrial", "vigintile_0008"): 5799023609,
    ("industrial", "vigintile_0009"): 6171496285,
    ("industrial", "vigintile_0010"): 6526432780,
    ("industrial", "vigintile_0011"): 6788523750,
    ("industrial", "vigintile_0012"): 7088745119,
    ("industrial", "vigintile_0013"): 7491427542,
    ("industrial", "vigintile_0014"): 8094340616,
    ("industrial", "vigintile_0015"): 8616578039,
    ("industrial", "vigintile_0016"): 9296006206,
    ("industrial", "vigintile_0017"): 9763999405,
    ("industrial", "vigintile_0018"): 9597169053,
    ("industrial", "vigintile_0020"): 8382927894,
    ("literature", "vigintile_0004"): 21118395886,
    ("literature", "vigintile_0005"): 7656058615,
    ("literature", "vigintile_0006"): 8224439316,
    ("literature", "vigintile_0007"): 9272956102,
    ("literature", "vigintile_0008"): 10662853526,
    ("literature", "vigintile_0009"): 11854205349,
    ("literature", "vigintile_0010"): 13336036358,
    ("literature", "vigintile_0011"): 15042562443,
    ("literature", "vigintile_0012"): 17032755896,
    ("literature", "vigintile_0013"): 19521479197,
    ("literature", "vigintile_0014"): 22476887816,
    ("literature", "vigintile_0015"): 26049278660,
    ("literature", "vigintile_0016"): 30075484506,
    ("literature", "vigintile_0017"): 37194045517,
    ("literature", "vigintile_0018"): 44840052684,
    ("literature", "vigintile_0020"): 33135383925,
    ("politics", "vigintile_0002"): 32507590891,
    ("politics", "vigintile_0003"): 16660527027,
    ("politics", "vigintile_0004"): 18674725049,
    ("politics", "vigintile_0005"): 21006243732,
    ("politics", "vigintile_0006"): 23350419349,
    ("politics", "vigintile_0007"): 25667136289,
    ("politics", "vigintile_0008"): 27918640507,
    ("politics", "vigintile_0009"): 30471396251,
    ("politics", "vigintile_0010"): 32604696589,
    ("politics", "vigintile_0011"): 35725116126,
    ("politics", "vigintile_0012"): 39049544488,
    ("politics", "vigintile_0013"): 42266367452,
    ("politics", "vigintile_0014"): 46264041537,
    ("politics", "vigintile_0015"): 49638204864,
    ("politics", "vigintile_0016"): 52060577506,
    ("politics", "vigintile_0017"): 54982586665,
    ("politics", "vigintile_0018"): 54899189281,
    ("politics", "vigintile_0020"): 44345803994,
    ("religion", "vigintile_0003"): 16370353791,
    ("religion", "vigintile_0004"): 6703738742,
    ("religion", "vigintile_0005"): 7385883295,
    ("religion", "vigintile_0006"): 8348516683,
    ("religion", "vigintile_0007"): 9329049590,
    ("religion", "vigintile_0008"): 10486424914,
    ("religion", "vigintile_0009"): 11711617020,
    ("religion", "vigintile_0010"): 13115953206,
    ("religion", "vigintile_0011"): 14859553989,
    ("religion", "vigintile_0012"): 16939311821,
    ("religion", "vigintile_0013"): 19327118412,
    ("religion", "vigintile_0014"): 22029209213,
    ("religion", "vigintile_0015"): 24512689584,
    ("religion", "vigintile_0016"): 26977090394,
    ("religion", "vigintile_0017"): 29540023901,
    ("religion", "vigintile_0018"): 31169467021,
    ("religion", "vigintile_0020"): 22153975639,
    ("science_math_and_technology", "vigintile_0002"): 18111251175,
    ("science_math_and_technology", "vigintile_0003"): 9639125101,
    ("science_math_and_technology", "vigintile_0004"): 10492295517,
    ("science_math_and_technology", "vigintile_0005"): 11850312670,
    ("science_math_and_technology", "vigintile_0006"): 12863130602,
    ("science_math_and_technology", "vigintile_0007"): 14383366997,
    ("science_math_and_technology", "vigintile_0008"): 15891709360,
    ("science_math_and_technology", "vigintile_0009"): 17555489128,
    ("science_math_and_technology", "vigintile_0010"): 19910231851,
    ("science_math_and_technology", "vigintile_0011"): 22600674540,
    ("science_math_and_technology", "vigintile_0012"): 25658752694,
    ("science_math_and_technology", "vigintile_0013"): 28572389538,
    ("science_math_and_technology", "vigintile_0014"): 31864575711,
    ("science_math_and_technology", "vigintile_0015"): 35836203481,
    ("science_math_and_technology", "vigintile_0016"): 40507138818,
    ("science_math_and_technology", "vigintile_0017"): 45607201390,
    ("science_math_and_technology", "vigintile_0018"): 45017623750,
    ("science_math_and_technology", "vigintile_0020"): 28827933065,
    ("social_life", "vigintile_0004"): 30717554560,
    ("social_life", "vigintile_0005"): 9866361393,
    ("social_life", "vigintile_0006"): 11169614789,
    ("social_life", "vigintile_0007"): 12781819518,
    ("social_life", "vigintile_0008"): 13782204715,
    ("social_life", "vigintile_0009"): 14786438487,
    ("social_life", "vigintile_0010"): 15756765058,
    ("social_life", "vigintile_0011"): 17200516386,
    ("social_life", "vigintile_0012"): 18941224342,
    ("social_life", "vigintile_0013"): 20530621792,
    ("social_life", "vigintile_0014"): 22744963943,
    ("social_life", "vigintile_0015"): 25200216737,
    ("social_life", "vigintile_0016"): 28514584288,
    ("social_life", "vigintile_0017"): 31040187579,
    ("social_life", "vigintile_0018"): 31394991907,
    ("social_life", "vigintile_0020"): 25936895620,
    ("software", "vigintile_0006"): 32117061885,
    ("software", "vigintile_0007"): 8665724520,
    ("software", "vigintile_0008"): 9145645658,
    ("software", "vigintile_0009"): 9892751280,
    ("software", "vigintile_0010"): 10421882023,
    ("software", "vigintile_0011"): 11699310630,
    ("software", "vigintile_0012"): 12759489042,
    ("software", "vigintile_0013"): 13886089091,
    ("software", "vigintile_0014"): 15668860891,
    ("software", "vigintile_0015"): 16478431606,
    ("software", "vigintile_0016"): 17081697541,
    ("software", "vigintile_0017"): 17164281226,
    ("software", "vigintile_0018"): 16589601797,
    ("software", "vigintile_0020"): 12830087014,
    ("software_development", "vigintile_0004"): 16879324824,
    ("software_development", "vigintile_0005"): 6339062753,
    ("software_development", "vigintile_0006"): 5772721624,
    ("software_development", "vigintile_0007"): 6344002662,
    ("software_development", "vigintile_0008"): 6953011298,
    ("software_development", "vigintile_0009"): 7724473425,
    ("software_development", "vigintile_0010"): 8481990976,
    ("software_development", "vigintile_0011"): 9539411903,
    ("software_development", "vigintile_0012"): 10583105975,
    ("software_development", "vigintile_0013"): 11768305164,
    ("software_development", "vigintile_0014"): 12688885464,
    ("software_development", "vigintile_0015"): 13746275942,
    ("software_development", "vigintile_0016"): 14851168785,
    ("software_development", "vigintile_0017"): 15977193031,
    ("software_development", "vigintile_0018"): 16227700826,
    ("software_development", "vigintile_0020"): 12042375753,
    ("sports_and_fitness", "vigintile_0003"): 38811193818,
    ("sports_and_fitness", "vigintile_0004"): 17103764389,
    ("sports_and_fitness", "vigintile_0005"): 17762824831,
    ("sports_and_fitness", "vigintile_0006"): 19431000135,
    ("sports_and_fitness", "vigintile_0007"): 21292225292,
    ("sports_and_fitness", "vigintile_0008"): 23471251716,
    ("sports_and_fitness", "vigintile_0009"): 25262186784,
    ("sports_and_fitness", "vigintile_0010"): 27370998300,
    ("sports_and_fitness", "vigintile_0011"): 29746225982,
    ("sports_and_fitness", "vigintile_0012"): 32140012835,
    ("sports_and_fitness", "vigintile_0013"): 34059771332,
    ("sports_and_fitness", "vigintile_0014"): 36407122917,
    ("sports_and_fitness", "vigintile_0015"): 38654716092,
    ("sports_and_fitness", "vigintile_0016"): 40324984441,
    ("sports_and_fitness", "vigintile_0017"): 41141580135,
    ("sports_and_fitness", "vigintile_0018"): 40279016521,
    ("sports_and_fitness", "vigintile_0020"): 33452047571,
    ("transportation", "vigintile_0005"): 31499579179,
    ("transportation", "vigintile_0006"): 8958001532,
    ("transportation", "vigintile_0007"): 7792416896,
    ("transportation", "vigintile_0008"): 8307707574,
    ("transportation", "vigintile_0009"): 8885646506,
    ("transportation", "vigintile_0010"): 9722889533,
    ("transportation", "vigintile_0011"): 10607321074,
    ("transportation", "vigintile_0012"): 11314388473,
    ("transportation", "vigintile_0013"): 12182106946,
    ("transportation", "vigintile_0014"): 13127058657,
    ("transportation", "vigintile_0015"): 14365986132,
    ("transportation", "vigintile_0016"): 15594583188,
    ("transportation", "vigintile_0017"): 16486914864,
    ("transportation", "vigintile_0018"): 16756286940,
    ("transportation", "vigintile_0020"): 14350122903,
    ("travel_and_tourism", "vigintile_0003"): 34108587771,
    ("travel_and_tourism", "vigintile_0004"): 12058033034,
    ("travel_and_tourism", "vigintile_0005"): 11796707308,
    ("travel_and_tourism", "vigintile_0006"): 12053087359,
    ("travel_and_tourism", "vigintile_0007"): 12321001196,
    ("travel_and_tourism", "vigintile_0008"): 12981307019,
    ("travel_and_tourism", "vigintile_0009"): 13604747851,
    ("travel_and_tourism", "vigintile_0010"): 14434303219,
    ("travel_and_tourism", "vigintile_0011"): 15420061236,
    ("travel_and_tourism", "vigintile_0012"): 16702776252,
    ("travel_and_tourism", "vigintile_0013"): 17961864743,
    ("travel_and_tourism", "vigintile_0014"): 19314565468,
    ("travel_and_tourism", "vigintile_0015"): 21536680423,
    ("travel_and_tourism", "vigintile_0016"): 23124727363,
    ("travel_and_tourism", "vigintile_0017"): 25205756492,
    ("travel_and_tourism", "vigintile_0018"): 25143098805,
    ("travel_and_tourism", "vigintile_0020"): 19927728166,
}
N = sum(N_tv.values())

def build_mixing_config(target_tokens, pstar):
    """ Build dolma 2 + upsampling config """
    REAL_CONFIG = {
        "pstar": pstar,
        "throwaway": 0.4,
        "target_tokens": target_tokens,
        "max_upsample": 7,
        "pool": [
            [int(vigintile.split("_")[-1]), name, tokens, ALL_DRESSED_S3_PATH + f"/{name}/{vigintile}/*.npy"]
            for (name, vigintile), tokens in N_tv.items()
        ],
    }
    REAL_PCONFIG = mu.process_config_dict(REAL_CONFIG)
    REAL_OUTPUT_INFO = mu.process_all(REAL_PCONFIG)

    GOOD_YAML = mu.make_good_yaml(REAL_OUTPUT_INFO)

    return GOOD_YAML


def build_threshold_config(pstar, threshold, total_size, pool_size, scaled_size):
    """ Build config by thresholding top x% of tokens by vigintile """
    
    #### Get total tokens in each domain
    domain_vigintiles = {}
    for (category, vigintile), token_count in N_tv.items():
        if category not in domain_vigintiles:
            domain_vigintiles[category] = []
        domain_vigintiles[category].append((vigintile, token_count))
    
    ### Get top [threshold] of vigintiles based on tokens
    selected_vigintiles = {}
    for category, vigintiles in domain_vigintiles.items():
        # Sort by vigintile number (higher number = higher quality)
        vigintiles.sort(key=lambda x: int(x[0].split('_')[-1]), reverse=True)
        
        total_tokens = sum(token_count for _, token_count in vigintiles)
        target_tokens = total_tokens * threshold
        
        cumulative_tokens = 0
        selected_vigintiles[category] = []
        
        for vigintile, token_count in vigintiles:
            if cumulative_tokens >= target_tokens:
                break
            selected_vigintiles[category].append((vigintile, token_count))
            cumulative_tokens += token_count

    #### Construct YAML
    sources = []
    for category, vigintiles in selected_vigintiles.items():
        paths = []
        for vigintile, _ in vigintiles:
            path = f"{ALL_DRESSED_S3_PATH}/{category}/{vigintile}/*.npy"
            paths.append(path)
        
        source = {
            "name": category,
            "paths": paths,
            "repetition_factor": 128,
            "max_repetition": 128,
            "max_repetition_ratio": 128,
            "target_ratio": pstar[category]
        }
        sources.append(source)

    #### Get target pool size (in data-constrained setting)
    target_pool_size = get_scaled_tokens(
        pool_size=pool_size, 
        total_size=total_size,
        actual_train_toks=scaled_size
    )

    print(f'{target_pool_size:,}')

    #### scale to match threshold repetition
    scaled_pool_size = (total_size / pool_size) * threshold * target_pool_size

    def get_counts(source_paths):
        #### count tokens with cache hits
        source_token_counts = {}
        for source_path in source_paths:
            token_counts = count_tokens_with_cache(
                source_path, ndtype=np.uint32
            )

            if isinstance(token_counts, int):
                # Single files return an int
                source_token_counts.update({source_path: token_counts})
            else:
                # Globs (*) return a dict
                source_token_counts.update(token_counts)
        return source_token_counts

    def process_source(source_idx_and_source):
        source_idx, source = source_idx_and_source

        source_size  = source["target_ratio"] * scaled_pool_size
        source_paths = source["paths"]

        ### count size of individual files
        source_token_counts = get_counts(source_paths)

        # Convert dict[file: count] -> list[(file, count)] tuples
        source_token_counts = list(source_token_counts.items())

        ### Randomly sample source_token_counts until we get to source_size
        random.shuffle(source_token_counts)
        
        sampled_source_paths = []
        current_tokens = 0
        for path, token_count in source_token_counts:
            if current_tokens >= source_size:
                break
            sampled_source_paths.append(path)
            current_tokens += token_count

        return source_idx, sampled_source_paths

    #### Sample paths up to the desired pool size
    with ThreadPoolExecutor() as executor:
        results = list(tqdm(executor.map(process_source, enumerate(sources)), total=len(sources), desc="Counting tokens"))

    ### Update with the sampled paths
    for source_idx, sampled_source_paths in results:
        sources[source_idx]["paths"] = sampled_source_paths

    ### Sanity check: Count tokens in sampled sources
    def count_source_tokens(source):
        source_token_counts = get_counts(source["paths"])
        return sum(source_token_counts.values())

    with ThreadPoolExecutor() as executor:
        token_counts = list(tqdm(executor.map(count_source_tokens, sources), total=len(sources), desc="Sanity checking token counts"))
    
    total_tokens = sum(token_counts)
    expected_pool = int(threshold*total_size)
    repetition = pool_size / expected_pool
    expected_tokens = int(scaled_size / repetition)

    print(f"Expected pool size:   {threshold:.2f} * {total_size:,} = {expected_pool:,}")
    print(f"Repeition:            {pool_size:,} / {expected_pool:,} = {repetition:.2f}")
    print(f"Scaled 1B train toks: {scaled_size:,} / {repetition:.2f} = {expected_tokens:,}")
    
    tolerance = 0.2 # Tolerate a 20% difference (we can't split a vigintile)
    diff_ratio = abs(total_tokens - expected_tokens) / expected_tokens
    assert diff_ratio <= tolerance, f"Token count difference {diff_ratio:.2%} exceeds tolerance {tolerance:.0%}: {total_tokens:,} vs {expected_tokens:,}"
    
    #### Write to YAML
    GOOD_YAML = {
        "dataset": {
            "sources": sources
        }
    }

    return GOOD_YAML


def create_new_config(name, description, dataset_config):
    # Load base config and update it
    with open(BASE_COOKBOOK_DIR / 'base.yaml', 'r') as f:
        base_config = yaml.safe_load(f)
    
    # Update with dataset from GOOD_YAML
    base_config.update(dataset_config)
    
    # Update name and description
    base_config["name"] = name
    base_config["description"] = description

    # Save the config to file
    BASE_COOKBOOK_DIR.mkdir(parents=True, exist_ok=True)
    output_file = BASE_COOKBOOK_DIR / f'{name}.yaml'
    
    with open(output_file, 'w') as f:
        yaml.dump(base_config, f, default_flow_style=False)
    
    print(f"Saved config to {output_file}")



if __name__ == '__main__':
    # POOL_SIZES = [3*TRILLION, 6*TRILLION, 18*TRILLION, 36*TRILLION]
    # POOL_SIZES = [3*TRILLION, 6*TRILLION]
    POOL_SIZES = [4.51*TRILLION]
    THRESHOLDS = [0.05, 0.1, 0.3, 0.5, 0.7]

    # Build our method
    for pool_size in POOL_SIZES:
        GOOD_YAML = build_mixing_config(target_tokens=pool_size, pstar=REAL_EXAMPLE_PSTAR)
        create_new_config(
            name=f"upsampling-ours-pool-{pool_size/TRILLION:.2f}T",
            description=f"Quality upsampling: our method with pool size {pool_size/TRILLION:.2f}T",
            dataset_config=GOOD_YAML
        )

    # Build baselines
    total_size = sum(N_tv.values()) # 8_138_554_042_628

    for threshold in THRESHOLDS:
        for pool_size in POOL_SIZES:
            if pool_size > total_size:
                raise NotImplementedError("I don't have the logic for constrained training yet.")

            print(f'Calculating {threshold:=}, {pool_size:=}')
            GOOD_YAML = build_threshold_config(
                pstar=NATURAL_DISTRIBUTION, 
                threshold=threshold, 
                total_size=total_size,
                pool_size=pool_size,
                scaled_size=TRAIN_TOKS_1B_5XC,
            )
            
            # print(yaml.dump(GOOD_YAML, default_flow_style=False))

            create_new_config(
                name=f"upsampling-top-{threshold}-pool-{pool_size/TRILLION:.2f}T",
                description=f"Quality upsampling: top {threshold*100}% with pool size {pool_size/TRILLION:.2f}T",
                dataset_config=GOOD_YAML
            )
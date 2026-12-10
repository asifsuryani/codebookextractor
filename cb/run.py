import sys
from .pipeline import Pipeline

if __name__ == "__main__":
    profile = Pipeline().analyze(sys.argv[1])
    print(profile.model_dump_json(indent=2))
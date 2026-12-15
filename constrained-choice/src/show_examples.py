import json, sys
import prompts as P
items = json.load(open(sys.argv[1]))["items"]
it = [i for i in items if i["split"] == "dev"][0]
for c in ["NONE", "REAL", "FORCED", "CAR_REMOVED", "FORCED_HINT"]:
    print("=" * 20, c); print(P.user_message(it, c, P.PERMS[0]))

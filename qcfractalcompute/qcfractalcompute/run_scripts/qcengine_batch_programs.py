import json

# This script returns the programs in qcengine that can run several inputs together ("batch"), and those that
# can stay loaded in the process that calls qcengine ("in_process")
# Like qcengine_list.py, it is meant to be run in the environment used for computation. Versions of
# qcengine without compute_batch result in empty lists (and therefore no batching)

if __name__ == "__main__":
    programs = {"batch": [], "in_process": []}

    try:
        import qcengine

        if hasattr(qcengine, "compute_batch"):
            for name in qcengine.list_available_programs():
                harness = qcengine.get_program(name)
                if getattr(harness, "default_batch_size", 1) > 1:
                    programs["batch"].append(name)
                if getattr(harness, "supports_in_process", False):
                    programs["in_process"].append(name)

    except ImportError:
        pass

    print(json.dumps(programs))

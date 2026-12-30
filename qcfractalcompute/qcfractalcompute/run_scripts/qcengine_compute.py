import json
import os
import select
import sys

import qcengine
import qcelemental.models._v1v2  # convert_v(QCEL_V1V2_SHIM_CODE) needs it; qcelemental only imports it on py314+
from qcelemental.models import QCEL_V1V2_SHIM_CODE

# From psi4/driver/p4util/python_helpers.py
# https://github.com/psi4/psi4/blob/master/psi4/driver/p4util/python_helpers.py
_qcvar_transitions = {
    "scsn-mp2 correlation energy": "scs(n)-mp2 correlation energy",
    "scsn-mp2 total energy": "scs(n)-mp2 total energy",
    "mayer_indices": "mayer indices",
    "wiberg_lowdin_indices": "wiberg lowdin indices",
    "lowdin_charges": "lowdin charges",
    "mulliken_charges": "mulliken charges",
    "(at) correction energy": "a-(t) correction energy",
    "ccsd(at) total energy": "a-ccsd(t) total energy",
    "ccsd(at) correlation energy": "a-ccsd(t) correlation energy",
    "cp-corrected 2-body interaction energy": "cp-corrected interaction energy through 2-body",
    "cp-corrected 3-body interaction energy": "cp-corrected interaction energy through 3-body",
    "cp-corrected 4-body interaction energy": "cp-corrected interaction energy through 4-body",
    "cp-corrected 5-body interaction energy": "cp-corrected interaction energy through 5-body",
    "nocp-corrected 2-body interaction energy": "nocp-corrected interaction energy through 2-body",
    "nocp-corrected 3-body interaction energy": "nocp-corrected interaction energy through 3-body",
    "nocp-corrected 4-body interaction energy": "nocp-corrected interaction energy through 4-body",
    "nocp-corrected 5-body interaction energy": "nocp-corrected interaction energy through 5-body",
    "vmfc-corrected 2-body interaction energy": "vmfc-corrected interaction energy through 2-body",
    "vmfc-corrected 3-body interaction energy": "vmfc-corrected interaction energy through 3-body",
    "vmfc-corrected 4-body interaction energy": "vmfc-corrected interaction energy through 4-body",
    "vmfc-corrected 5-body interaction energy": "vmfc-corrected interaction energy through 5-body",
    "counterpoise corrected total energy": "cp-corrected total energy",
    "counterpoise corrected interaction energy": "cp-corrected interaction energy",
    "non-counterpoise corrected total energy": "nocp-corrected total energy",
    "non-counterpoise corrected interaction energy": "nocp-corrected interaction energy",
    "valiron-mayer function couterpoise total energy": "valiron-mayer function counterpoise total energy",  # note misspelling
    "valiron-mayer function couterpoise interaction energy": "vmfc-corrected interaction energy",  # note misspelling
}


def _finalize(ret):
    """Clean up the qcvars of a successful AtomicResult, and convert any result to a dictionary"""

    # Hacky - handle keys in qcvars
    if ret.success and ret.extras and "qcvars" in ret.extras:
        # Make qcvars keys all lowercase
        ret.extras["qcvars"] = {k.lower(): v for k, v in ret.extras["qcvars"].items()}

        # Remove any from qcvars that are in properties (but with underscores)
        prop_dict = ret.properties.model_dump()
        to_delete = [k for k in ret.extras["qcvars"].keys() if k.replace(" ", "_") in prop_dict.keys()]
        for k in to_delete:
            ret.extras["qcvars"].pop(k)

        # Replace any names with underscores (and other modifications)
        ret.extras["qcvars"] = {_qcvar_transitions.get(k, k): v for k, v in ret.extras["qcvars"].items()}

    # Still the one place that uses pydantic v1 models
    return ret.convert_v(QCEL_V1V2_SHIM_CODE).model_dump(mode="json")


def _serve(json_in, json_out, idle_timeout):
    """Runs batches (one per line of input) until there is nothing more to do"""

    # There is never more than one line waiting, so nothing can be left in the buffer of json_in
    while select.select([json_in], [], [], idle_timeout)[0]:
        line = json_in.readline()
        if not line:
            break

        ret = [_finalize(x) for x in qcengine.compute_batch(**json.loads(line), return_version=2)]
        json_out.write(json.dumps(ret) + "\n")
        json_out.flush()


if __name__ == "__main__":
    # Programs may print to stdout, which would make our json unreadable. So send anything else to stderr
    json_out = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)

    if sys.argv[1] == "--serve":
        # Similarly, programs must not read our input
        json_in = os.fdopen(os.dup(0), "r")
        os.dup2(os.open(os.devnull, os.O_RDONLY), 0)

        _serve(json_in, json_out, float(sys.argv[2]))
        sys.exit()

    with open(sys.argv[1], "r") as f:
        function_kwargs = json.load(f)

    if "procedure" in function_kwargs:
        function_kwargs["program"] = function_kwargs.pop("procedure")

    ret = _finalize(qcengine.compute(**function_kwargs, return_dict=False, return_version=2))

    with json_out:
        json.dump(ret, json_out)

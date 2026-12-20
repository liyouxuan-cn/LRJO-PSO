"""Trusted caller boundary: original L3 records stay outside the L2 engine."""
from copy import deepcopy
from types import SimpleNamespace

from .auxiliary import AuxiliaryService, exact_token
from .ledger import IdentityConflict
from .model import canonical_request


def model_view(scene):
    """Geometry/communication and exact identity only; no users or radio data."""
    fields=("m","bounds","z_min","z_max","root","launch","obstacles","Rc","H",
            "d_safe","tau_geom","tau_dist","tau_key","D_S","hover_lower","hover_upper",
            "scene_id","config_hash")
    data={key:deepcopy(getattr(scene,key)) for key in fields}
    base_meta=scene.meta(0)
    data["meta"]=lambda call_id: {**base_meta,"call_id":call_id}
    return SimpleNamespace(**data)


class RepairBoundary:
    def __init__(self, evaluator, resolver=None, *, namespace="l2-projection", expected_run_id=None):
        if resolver is not None and not expected_run_id:
            raise ValueError("An external receipt resolver must bind its original run_id")
        self.evaluator = evaluator
        self.resolver = resolver
        self.expected_run_id = expected_run_id
        self._records = {}
        self.aux = AuxiliaryService(evaluator, receipt_resolver=self._resolve,
                                    namespace=namespace)

    def _resolve(self, ref):
        if ref.get("run_id") != self.expected_run_id:
            raise IdentityConflict("Repair receipt reference belongs to another run")
        if self.resolver is not None:
            return self.resolver(ref["call_id"])
        record = self._records[ref["call_id"]]
        request = canonical_request(self.evaluator.scene,record["u"],record["positions"])
        request["meta"] = record["receipt"]["envelope"]
        return request,record["receipt"]

    def project(self, record, role="raw"):
        cid = record["call_id"]
        if "receipt" not in record:
            raise IdentityConflict("Only the trusted caller can project an original receipt")
        if not record.get("run_id"):
            raise IdentityConflict("Original repair receipt requires an explicit run identity")
        if self.expected_run_id is None:
            self.expected_run_id = record["run_id"]
        if record["run_id"] != self.expected_run_id:
            raise IdentityConflict("Original repair receipt belongs to another run")
        self._records[cid] = record
        ref = {"call_id":cid}
        if "run_id" in record:
            ref["run_id"] = record["run_id"]
        layout = self.aux.seal_layout(record["u"],record["positions"],self.evaluator.identity,
            layout_ref=f"{self.aux.namespace}/call/{cid}", receipt_ref=ref)
        response = self.aux.repair_projection(layout,ref,role,self.evaluator.identity)
        if response["query_state"] != "complete":
            raise IdentityConflict("Could not authenticate minimal repair projection: "+str(response))
        view = {"u":deepcopy(record["u"]),"positions":deepcopy(record["positions"]),
                "call_id":cid,"projection":deepcopy(response["payload"])}
        if "run_id" in record:
            view["run_id"] = record["run_id"]
        return view

    def validate(self, view):
        expected_keys={"u","positions","call_id","projection"}
        if set(view)-expected_keys-{"run_id"} or not expected_keys <= set(view):
            raise IdentityConflict("Unexpected data across minimal L2 input boundary")
        request, receipt = self._resolve({"call_id":view["call_id"],"run_id":view.get("run_id")})
        record = {"u":view["u"],"positions":view["positions"],
                  "call_id":view["call_id"],"receipt":receipt}
        if "run_id" in view:
            record["run_id"] = view["run_id"]
        if exact_token(canonical_request(self.evaluator.scene,view["u"],view["positions"])) != exact_token(
                canonical_request(self.evaluator.scene,request["u"],request["positions"])):
            raise IdentityConflict("Projection layout does not match its original request")
        rebuilt = self.project(record,view["projection"]["raw_or_source"])
        if exact_token(rebuilt) != exact_token(view):
            raise IdentityConflict("Repair projection disagrees with original L3 record")


def project_record(evaluator, record, role="raw"):
    """Convenience for standalone correctness fixtures; caller retains full record."""
    return RepairBoundary(evaluator).project(record,role)

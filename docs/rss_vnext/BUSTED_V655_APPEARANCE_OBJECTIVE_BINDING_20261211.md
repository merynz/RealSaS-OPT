# V65.5 — Native TRS appearance candidate owner closure (2026-12-11)

Actual CPU appearance retry: 20261211T163208737555Z, source commit
3968c8e51c6db4a1576f527994572d29b05ee81a.
https://drive.google.com/drive/folders/1umZ30mpKNOxTkfsuQfdZdbSN7qA52fII
STATUS: PASS_CANDIDATE_ONLY, 15/15 binding/context/replay; 5/5 isolated
appearance binding tests. 13 base-color actors, 706284 base samples,
two typed-diffuse actors SK274/SK363, 213528 diffuse samples. SK290
six scene rows excluded. No zero-area sample loss reported. 3 external
local evidence pins, 12 retained measurement receipt/array captures.
No fresh independent shader evaluation is claimed by the capture/replay.
Model/optimizer/teacher/training admission false in that run. Initial
retry HOLD was a notebook sample-barycentric witness mismatch; corrected
by retaining previous (.25,.25,.5) witness policy, not relaxing a pin.

Owner wiring: 9e8baa78fc4de95cb887f983652b153ed8c3031d (record encoder),
eb5b90de9fc3d4301d218dad7d93a074b3940d88 / 7c795d828d38e5e07c5554e6666c5028cebaf592
(native diagnostic objective, existing native_material_appearance weight key).
6c92b042b9aa263f5cf47931f8de858eb98ce79b adds full synthetic glTF/actor-scope/
structural/appearance-owner regression through actual coupled model forward
and backward. Includes typed diffuse omission and binding tamper rejection.
These new tests have not been locally executed; CI pending at time of writing.

Candidate geometry encoder still rejects arbitrary appearance; explicit
evidence bundle replays exact source + structural + appearance identity,
returns the verified base target alongside latent and integer topology.
Default legacy return unchanged. Diagnostic review includes appearance pin
and independently supplied role pin if present. Only nonempty base target
enters the existing face-addressed loss. Unknown context remains zero and
does not create an opacity-negative target. Production registry unchanged;
all diagnostic results remain nonadmitted. Existing appearance projection
is per-vertex premultiplied moments: cannot assume high-frequency texture
capacity. Diffuse remains typed evidence, not a learned base-color label.

Next: validate new tests and actual forward/backward on a measured diverse
actor subset, then native capacity/free decode and reconstruction, including
appearance detail. Qualify independent FRAME and SLR evidence without
forcing unknowns. No inference that 15 VAL candidates authorize training;
distinct actual learning-purpose rights/split admission still necessary.
FLOW, IRIS and production checkpoint not qualified.

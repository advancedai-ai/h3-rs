# NoMac test plan: `h3 check --backend metal`

Hardware gate for the native Metal backend (`docs/metal.md`): run
`h3 check --backend metal` on a real Apple Silicon Mac. The route is
**NoMac** (on-demand cloud Macs for agents, nomac.app) — $0.90/hr billed
per minute, prepaid credit, M4–M6, Xcode preinstalled, access over MCP.

## Preconditions (already true)

- NoMac is connected: connector `custom.nomac`, helper
  `~/workspace/custom-connectors/custom.nomac/bin/client.py`, doc at
  `~/workspace/custom-connectors/custom.nomac/CONNECTOR.md`.
- Credit verified 2026-12-07: **$10.00 spendable = 11.1 hours**, $0.90/hr,
  no Mac running, auto top-up OFF.
- Branch `metal-target` pushed to `zaitrarrio/h3-rs` (this plan runs
  against that branch's tip) — or, if not pushed, the working copy under
  `~/workspace/h3-metal/repo/` is synced to the Mac another way.

## Cost and limits

- A check-only session is expected to take **15–30 minutes** of Mac time
  (clone + release build of the workspace + the check run): **~$0.25–$0.45**.
- `start_mac` defaults: 2 h max, $5 spend cap, 10 min idle timeout. Set
  the spend cap explicitly and stop the Mac as soon as the check output is
  captured. One Mac at a time on this account.
- **Do not start a billable Mac without the user confirming the spend.**

## Script (run from this VM, in order)

```bash
# 1. Prove the connection and the credit (free read, no Mac started).
echo '{}' > /tmp/nomac-credits-args.json
python3 ~/workspace/custom-connectors/custom.nomac/bin/client.py call-tool \
  --name get_mac_credits --arguments-file /tmp/nomac-credits-args.json
# expect: spendable $10.00 / 39960 s, $0.90/hr, no Mac running

# 2. Start a Mac (BILLABLE — only after the user confirms the spend).
#    limits: 30 min max, $2 spend cap, 10 min idle timeout.
cat > /tmp/nomac-start-args.json <<'EOF'
{
  "limits": {
    "max_duration_seconds": 1800,
    "spend_cap_microunits": 2000000,
    "idle_timeout_seconds": 600
  },
  "request_key": "h3-metal-check-1"
}
EOF
python3 ~/workspace/custom-connectors/custom.nomac/bin/client.py call-tool \
  --name start_mac --arguments-file /tmp/nomac-start-args.json
# record the returned session_id

# 3. On the Mac: clone the branch and build.
#    (Run each block with exec_mac, session_id from step 2; wait on long
#    jobs with get_mac_job rather than re-running them.)
#    a. Check the toolchain:
#       rustc --version && cargo --version || curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
#       (NoMac Macs ship Xcode; Rust is installed only if present — install
#       via rustup if the check above fails, then `source $HOME/.cargo/env`.)
#    b. Clone and build:
#       git clone --depth 1 --branch metal-target https://github.com/zaitrarrio/h3-rs.git h3-metal
#       cd h3-metal && cargo build --release --features metal
#    c. The gate — full conformance against the CPU reference:
#       ./target/release/h3 check --backend metal
#       (tolerance 1e-2; expect every case "ok". Record any FAIL with its
#       rel error verbatim — do not re-run to make it pass.)
#    d. The crate's own conformance tests:
#       cargo test -p h3-metal
#    e. CPU reference sanity on the same Mac:
#       ./target/release/h3 check --backend cpu --ops-only

# 4. Stop the Mac as soon as the output is captured (BILLABLE until stopped).
python3 ~/workspace/custom-connectors/custom.nomac/bin/client.py call-tool \
  --name stop_mac --arguments-file /tmp/nomac-stop-args.json
# /tmp/nomac-stop-args.json: {"session_id": "<session_id from step 2>"}
```

## If the check fails

- A compile error in an `.metal` shader prints the Metal compiler message
  (the crate panics with it; `H3_METAL_DUMP_LIB=1` writes
  `h3-metal-<key>.metal` next to the working directory on failure).
- A numeric FAIL is a real bug until proven otherwise: fix it on Linux
  (the MSL source is plain text; the Rust dispatch is checkable with
  `cargo check -p h3-metal --target aarch64-apple-darwin`), push the fix
  to `metal-target`, and re-run this plan — do not weaken the tolerance
  or drop the failing case.

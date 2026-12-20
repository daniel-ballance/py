"""Review sequences shared by real Ghostty windows. Only codemode submits model turns."""

SMOKE = [
    "type /help ;; key return ;; sleep 0.8 ;; shot help",
    "type /hotkeys ;; key return ;; sleep 0.8 ;; shot hotkeys",
    "type / ;; sleep 0.6 ;; shot slash-menu ;; key escape ;; hotkey ctrl u",
    "hotkey ctrl l ;; sleep 1 ;; shot model-modal ;; key escape",
    "type /session ;; key return ;; sleep 0.8 ;; shot session",
    "type /tree ;; key return ;; sleep 1 ;; shot tree ;; key escape",
    "type /resume ;; key return ;; sleep 1 ;; shot resume ;; key escape",
    "type /thinking ;; key return ;; sleep 0.8 ;; shot thinking ;; key escape",
    "type /plugins ;; key return ;; sleep 0.8 ;; shot plugins",
    "type !git status --short ;; key return ;; sleep 1.5 ;; shot bang",
    "type /nope ;; key return ;; sleep 0.5 ;; shot unknown",
]


LAYOUT = [
    "key f1 ;; sleep 0.6 ;; shot palette ;; type resume ;; sleep 0.5 ;; shot search ;; key escape",
    "type /scoped-models ;; key return ;; sleep 0.6 ;; shot scoped ;; key escape",
    "type /resume ;; key return ;; sleep 0.6 ;; shot resume ;; key escape",
    "type /thinking ;; key return ;; sleep 0.6 ;; shot effort ;; key escape",
    "type first line ;; hotkey shift return ;; type second line ;; shot multiline ;; hotkey ctrl c",
    "sleep 1.2 ;; type /hotkeys ;; key return ;; sleep .5 ;; key pageup ;; sleep .4 ;; shot scroll",
    "hotkey ctrl end ;; sleep 0.5 ;; shot latest",
]

_READ = "In a single code mode call, read README.md and src/calc.py and return both texts."
_EDIT = (
    "In code mode use edit to replace 'A tiny calculator.' with 'A small calculator.' in README.md."
)
_SHELL = (
    "In one code mode call use the shell to run sleep 5 && head -40 long.txt and return its output."
)
_FAIL = "In code mode use the read tool once on missing.txt. Let it fail. No retry."
_CANCEL = "In code mode use the shell to run sleep 15 in the foreground. Wait for it to finish."

CODEMODE = [
    f"type {_READ} Reply with the function names only. ;; key return ;; sleep 8 ;; shot reads",
    "hotkey ctrl o ;; sleep 0.5 ;; shot expanded ;; hotkey ctrl o",
    f"type {_EDIT} Reply briefly. ;; key return ;; sleep 8 ;; shot edit",
    f"type {_SHELL} Reply only DONE. ;; key return ;; sleep 3 ;; shot running",
    "sleep 8 ;; shot shell ;; hotkey ctrl o ;; sleep 0.5 ;; shot long ;; hotkey ctrl o",
    f"type {_FAIL} Reply briefly. ;; key return ;; sleep 7 ;; shot failure",
    f"type {_CANCEL} ;; key return ;; sleep 4 ;; shot cancelling",
    "key escape ;; sleep 2 ;; shot cancelled",
]

TOURS = {"smoke": SMOKE, "layout": LAYOUT, "codemode": CODEMODE}

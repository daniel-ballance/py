"""Ghostty tours. Code mode, split, steer, queues and batched submit live turns."""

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

_PAIR = (
    "In one run_code call use read_file on README.md then src/calc.py and return both texts. "
    "Reply with just the three function names."
)
_PARALLEL = (
    "In one run_code call use asyncio.gather with shell(command='sleep 4 && echo ONE') "
    "then shell(command='echo TWO') and print both results, then return 42. Reply DONE only."
)
_CAUGHT = (
    "In a single run_code call try edit_file on absent.txt changing x to y. "
    "Catch the exception, print CAUGHT and return 17. Never create it or retry. Reply DONE only."
)
_MANY = (
    "In one run_code use a for loop to call read_file on README.md exactly 40 times. "
    "Return just the count. Reply DONE only."
)
_INTERRUPT = (
    "Use a single run_code to read README.md then run shell sleep 15 in foreground "
    "and wait for it. Return just its output. Reply DONE only."
)

SPLIT = [
    f"type {_PAIR} ;; key return ;; sleep 9 ;; shot compact",
    "hotkey ctrl o ;; sleep 0.6 ;; shot full ;; hotkey ctrl o",
    f"type {_PARALLEL} ;; key return ;; sleep 4 ;; shot parallel ;; sleep 8 ;; shot both",
    f"type {_CAUGHT} ;; key return ;; sleep 10 ;; shot caught",
    f"type {_MANY} ;; key return ;; sleep 16 ;; shot many",
    "hotkey ctrl o ;; sleep 1 ;; shot many-open ;; hotkey ctrl o ;; sleep 0.5",
    f"type {_INTERRUPT} ;; key return ;; sleep 5 ;; shot cancelling",
    "key escape ;; sleep 2 ;; shot cancelled",
]

STEER = [
    (
        "type Run sleep 12 then echo READY with shell in one run_code. "
        "When it finishes reply only with the codename I send while it runs. "
        ";; key return ;; sleep 4 ;; type The codename is KESTREL. ;; key return "
        ";; type Reply FOLLOW only. ;; hotkey alt return ;; sleep .4 ;; shot pending "
        ";; sleep 5 ;; "
        + " ;; ".join(f"shot delivery-{n}" for n in range(16))
        + " ;; sleep 6 ;; shot response"
    ),
    (
        "type Run sleep 20 using shell in code mode and wait. ;; key return ;; sleep 4 "
        ";; type Change the plan. ;; key return ;; type Check tests later. ;; hotkey alt return "
        ";; sleep .5 ;; shot escape-pending ;; key escape ;; sleep 2 ;; shot escape "
        ";; hotkey ctrl c ;; sleep 1.5"
    ),
    (
        "type Respond with a Markdown table of integers 1 through 45, their squares, cubes and "
        "fourth powers. No code or tools. ;; key return ;; sleep 3 ;; type My first word is BLUE. "
        ";; key return ;; type Second word BIRD. Reply with both words. ;; key return "
        ";; sleep .4 ;; shot text-pending ;; sleep 32 ;; shot text-done"
    ),
]

_WAIT = "Run sleep 14 in the shell once, wait for it to finish and reply only READY."
QUEUES = [
    (
        f"type {_WAIT} ;; key return ;; sleep 4 ;; type Say BLUE instead. ;; key return "
        ";; type Reply only LATER. ;; hotkey alt return ;; type Say GREEN instead. ;; key return "
        ";; type Reply only LAST. ;; hotkey ctrl q ;; sleep .5 ;; shot pending "
        ";; sleep 20 ;; shot done"
    )
]
BATCHED = [
    (
        f"type {_WAIT} ;; key f2 ;; sleep 4 ;; type Say BLUE instead. ;; key f2 "
        ";; type Append GREEN to that. ;; key f2 ;; type Reply with just these words. ;; key f3 "
        ";; type EAST WEST ;; key f3 ;; sleep .5 ;; shot pending "
        ";; sleep 20 ;; shot done"
    )
]
RECALL_KEYS = [
    (
        "shot cards ;; key f10 ;; sleep .6 ;; shot expanded ;; key f10 ;; sleep .6 "
        ";; key pageup ;; sleep .5 ;; shot split ;; hotkey ctrl end ;; sleep .4"
    ),
    (
        "key f6 ;; sleep 1 ;; shot model ;; key f12 ;; key f7 ;; sleep .8 "
        ";; key f8 ;; sleep .5 ;; shot sessions ;; key f12"
    ),
]

TOURS = {
    "smoke": SMOKE,
    "layout": LAYOUT,
    "codemode": CODEMODE,
    "split": SPLIT,
    "steer": STEER,
    "queues": QUEUES,
    "batched": BATCHED,
    "recall-keys": RECALL_KEYS,
}

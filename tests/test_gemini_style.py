"""the move style reaches the Gemini Live setup (opt-in). Default ("callfirst") = the setup byte for byte;
"parallel" = rtc's parallel style text + gemini_live.PARALLEL_NOTE (planner sessions only). No network.
    <hub venv python> -I tests/test_gemini_style.py
"""
import json, os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app"))
import gemini_live, rtc  # noqa: E402


def instr(sf):
    return sf["setup"]["systemInstruction"]["parts"][0]["text"]


class GeminiStyle(unittest.TestCase):
    def test_default_is_callfirst(self):
        a = gemini_live.setup_for("gemini", "Muse", "plush companion", "shimmer", "muse", planner=True)
        b = gemini_live.setup_for("gemini", "Muse", "plush companion", "shimmer", "muse", planner=True, style="callfirst")
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))
        self.assertIn(rtc.P_STYLES["callfirst"], instr(a))
        self.assertNotIn(gemini_live.PARALLEL_NOTE, instr(a))

    def test_parallel(self):
        p = gemini_live.setup_for("gemini", "Muse", "plush companion", "shimmer", "muse", planner=True, style="parallel")
        t = instr(p)
        self.assertIn(rtc.P_STYLES["parallel"], t)
        self.assertNotIn(rtc.P_STYLES["callfirst"], t)
        self.assertIn(gemini_live.PARALLEL_NOTE, t)
        self.assertIn(rtc.ACTION_TOOL, gemini_live.PARALLEL_NOTE)

    def test_unknown_style_and_think_mode(self):
        a = gemini_live.setup_for("gemini", "Muse", "plush companion", "shimmer", "muse", planner=True)
        u = gemini_live.setup_for("gemini", "Muse", "plush companion", "shimmer", "muse", planner=True, style="bogus")
        self.assertEqual(instr(a), instr(u))
        t = gemini_live.setup_for("gemini-think", "Muse", "plush companion", "shimmer", "muse", style="parallel")
        self.assertNotIn(gemini_live.PARALLEL_NOTE, instr(t))   # the thinking model keeps the planner-off session


if __name__ == "__main__":
    unittest.main()

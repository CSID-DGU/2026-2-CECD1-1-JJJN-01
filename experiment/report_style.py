"""The page style shared by report.py and report_b.py."""
CSS = """
:root { --ink:#1c2330; --sub:#5b6676; --line:#dfe4ec; --bg:#f6f7fa; --card:#fff; --accent:#1f6feb; --accent-bg:#eaf2ff;
        --fg:#1c2330; --muted:#5b6676; --s1:#2a78d6; --s2:#eb6834; --s3:#1baf7a; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink); line-height:1.65; font-size:15px;
       font-family:"Pretendard","Malgun Gothic","Apple SD Gothic Neo",system-ui,sans-serif; }
main { max-width:1060px; margin:0 auto; padding:40px 24px 80px; }
h1 { font-size:28px; margin:0 0 6px; letter-spacing:-0.3px; }
h2 { font-size:20px; margin:44px 0 12px; padding-top:18px; border-top:1px solid var(--line); }
h3 { font-size:16px; margin:22px 0 8px; }
p { margin:8px 0; } ul,ol { margin:6px 0; padding-left:22px; } li { margin:4px 0; }
.meta { color:var(--sub); font-size:13px; }
.lead { font-size:16px; background:var(--card); border:1px solid var(--line); border-left:4px solid var(--accent);
        border-radius:8px; padding:14px 18px; margin:18px 0; }
.lead ol { margin:6px 0 0; }
table { width:100%; border-collapse:collapse; background:var(--card); border:1px solid var(--line); margin:10px 0 14px; font-size:13.5px; }
th,td { padding:7px 10px; border-bottom:1px solid var(--line); text-align:left; vertical-align:top; }
th { background:#eef1f6; font-weight:600; }
td.num,th.num { text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; }
tr.key td { background:#f7faff; }
.hd-a { text-align:center; } .hd-b { text-align:center; background:#f4efe6; }
.ci { color:var(--sub); font-size:12px; font-weight:400; }
.m { color:var(--accent); font-weight:700; }
.fig { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:12px 14px; margin:12px 0; }
.fig p { color:var(--sub); font-size:13px; margin:6px 2px 0; }
.note { background:#fff6e0; border:1px solid #f0d9a4; color:#5c3a00; border-radius:8px; padding:10px 14px; margin:12px 0; font-size:14px; }
code { background:#eef1f6; padding:1px 5px; border-radius:4px; font-size:13px; font-family:Consolas,"D2Coding",monospace; }
pre { background:#10151f; color:#e6ebf3; padding:14px 16px; border-radius:8px; overflow-x:auto; font-size:13px; }
pre code { background:none; color:inherit; padding:0; }
@media (max-width:760px) { table { display:block; overflow-x:auto; } }
"""

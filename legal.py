"""Privacy Policy and Terms of Service pages.

OpenRouter's provider application requires a public URL for each. These are
served by the front door so they live at a stable https:// address without
another host to maintain.

NOT LEGAL ADVICE — a starting draft written to match what this stack actually
does. The parts that matter and must stay accurate:

  * long-context recall works by persisting prompt content to disk (the HRR
    spill). That is prompt retention, and saying otherwise would be false.
  * no training on prompts or completions.
  * metering records token counts and key ids, not prompt text.

Fill the [BRACKETED] fields before publishing.
"""
import os

OPERATOR = os.environ.get("LEGAL_OPERATOR") or "[COMPANY NAME]"
CONTACT = os.environ.get("LEGAL_CONTACT") or "[CONTACT EMAIL]"
JURISDICTION = os.environ.get("LEGAL_JURISDICTION") or "[JURISDICTION]"
SPILL_RETENTION = os.environ.get("LEGAL_SPILL_RETENTION") or "30 days"
UPDATED = os.environ.get("LEGAL_UPDATED") or "13 August 2026"

_CSS = """
body{max-width:46rem;margin:3rem auto;padding:0 1.25rem;
font:16px/1.65 -apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;color:#111}
h1{font-size:1.6rem;margin-bottom:.25rem}h2{font-size:1.1rem;margin-top:2rem}
.updated{color:#666;font-size:.9rem;margin-top:0}
code{background:#f4f4f5;padding:.1rem .3rem;border-radius:3px;font-size:.9em}
"""


def _page(title: str, body: str) -> str:
    return (
        "<!doctype html><html lang=en><head><meta charset=utf-8>"
        f"<meta name=viewport content='width=device-width,initial-scale=1'>"
        f"<title>{title} — leCore</title><style>{_CSS}</style></head>"
        f"<body data-page='{title.lower().replace(' ', '-')}'>{body}</body></html>"
    )


LANDING_HTML = _page(
    "leCore",
    f"""
<h1>leCore</h1>
<p class=updated>Bind once. Ask cheaply. Forever.</p>

<p>Every other API charges you for the whole prompt, every single turn. Send a
100,000-word document and ask ten questions about it, and you pay for that document
ten times.</p>

<p><strong>leCore separates the corpus from the question.</strong> Load your material
once into a holographic (HRR) memory layer. After that, each question costs only what
the question costs — the model retrieves exactly the passages it needs. Your corpus
can grow indefinitely; your per-request GPU cost does not move.</p>

<h2>Measured on this deployment</h2>
<table>
  <tr><td>Context bound</td><td><strong>99,000,000 words</strong> (33 bind items)</td></tr>
  <tr><td>Answer latency</td><td>9.6&nbsp;s</td></tr>
  <tr><td>Question payload</td><td><strong>155 bytes</strong></td></tr>
  <tr><td>GPU tokens for the answer</td><td><strong>938</strong></td></tr>
  <tr><td>Recall</td><td>exact — a single fact retrieved from the middle</td></tr>
</table>
<p class=updated>938 GPU tokens against 99 million words. Needle-in-a-haystack,
verified end to end.</p>

<h2>How you use it</h2>
<pre><code>POST /v1/hrr/bind        # load your corpus, in chunks, get a context_id
POST /v1/chat/completions # ask, with X-HRR-Context: &lt;context_id&gt;</code></pre>
<p>Or ignore all of that and just send a normal OpenAI chat request — long prompts
spill into memory automatically.</p>

<h2>Model</h2>
<p><code>deepseek-v4-flash</code> — a DeepSeek-V4-Flash-0731 overlay (MIT, 284B MoE /
13B active) with HRR memory written into unused embedding rows.
<a href="https://huggingface.co/staccs/lecore-deepseek-v4-flash-hrr">Model card</a> ·
<a href="https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731">Base model</a></p>

<h2>API</h2>
<p>OpenAI drop-in. Point any OpenAI client at:</p>
<p><code>https://lecore-front.fly.dev/v1</code></p>
<p>Served on 2&times; NVIDIA H200 SXM. Access is by issued API key —
<a href="mailto:{CONTACT}">request one</a>.</p>

<h2>Legal</h2>
<p><a href="/privacy">Privacy Policy</a> · <a href="/terms">Terms of Service</a></p>

<p class=updated>{OPERATOR}</p>
""",
)


PRIVACY_HTML = _page(
    "Privacy Policy",
    f"""
<h1>Privacy Policy</h1>
<p class=updated>leCore — last updated {UPDATED}</p>

<h2>Who we are</h2>
<p>The leCore inference API ("the Service") is operated by {OPERATOR}. Contact:
<a href="mailto:{CONTACT}">{CONTACT}</a>.</p>

<h2>What we process</h2>
<ul>
  <li><strong>Prompts and completions</strong> you send to and receive from the Service.</li>
  <li><strong>Request metadata</strong> — timestamps, token counts, API key identifier,
      and model name — recorded for metering and abuse prevention.</li>
</ul>

<h2>How long context is stored — please read</h2>
<p>The Service provides long-context recall by writing prompt content that exceeds
the model's live window into a persistent memory store (our "HRR spill"). This is
how the product works: material you send is <strong>written to disk</strong> so it can
be retrieved on later turns of the same conversation.</p>
<ul>
  <li>Spilled content is scoped to a conversation thread and is not shared between
      API keys or between customers.</li>
  <li>Spilled content is retained for <strong>{SPILL_RETENTION}</strong> from last
      access, then deleted.</li>
  <li>You can isolate or discard a context at any time by using a new
      <code>X-HRR-Thread</code> value; send <code>X-HRR-Sticky: off</code> to disable
      persistence for a request.</li>
</ul>

<h2>What we do not do</h2>
<ul>
  <li>We do <strong>not</strong> train models on your prompts or completions.</li>
  <li>We do <strong>not</strong> sell your data or share it with third parties for
      advertising.</li>
  <li>We do <strong>not</strong> log prompt or completion text outside the spill store
      described above.</li>
</ul>

<h2>Subprocessors</h2>
<p>The Service runs on third-party infrastructure providers who process data solely to
host it: compute and storage (Runpod), and edge/API hosting (Fly.io).</p>

<h2>Security</h2>
<p>Access requires an API key. Keys can be revoked on request. Transport is TLS.</p>

<h2>Your rights</h2>
<p>Write to <a href="mailto:{CONTACT}">{CONTACT}</a> to request deletion of stored
context associated with your API key, or a copy of the metadata we hold. We respond
within 30 days.</p>

<h2>Changes</h2>
<p>Material changes will be reflected here with an updated date.</p>
""",
)


TERMS_HTML = _page(
    "Terms of Service",
    f"""
<h1>Terms of Service</h1>
<p class=updated>leCore — last updated {UPDATED}</p>

<h2>1. Agreement</h2>
<p>By using the leCore inference API ("the Service"), operated by {OPERATOR}, you agree
to these Terms. If you use the Service on behalf of an organisation, you represent that
you may bind it.</p>

<h2>2. Access</h2>
<p>Access requires an API key issued by us. You are responsible for keeping it secret
and for all activity under it. We may rate-limit, suspend, or revoke keys — including
for non-payment, abuse, or to protect the Service.</p>

<h2>3. Acceptable use</h2>
<p>You may not use the Service to break the law, to generate content that sexually
exploits minors, to target individuals with harassment, to build weapons or malware,
or to attempt to disrupt, reverse-engineer or overload the Service or its
infrastructure.</p>

<h2>4. Your content</h2>
<p>You retain ownership of the inputs you submit and, as between you and us, of the
outputs returned to you. You are responsible for having the rights to submit your
inputs. Handling of that content is described in our
<a href="/privacy">Privacy Policy</a>, including the persistence required for
long-context recall.</p>

<h2>5. Model and licensing</h2>
<p>The Service serves a derivative of DeepSeek-V4-Flash-0731, which is MIT licensed.
Outputs are generated by a statistical model and may be inaccurate. Do not rely on
them for medical, legal, financial or other professional decisions.</p>

<h2>6. Availability</h2>
<p>The Service is provided on an "as is" and "as available" basis, with no uptime
commitment unless separately agreed in writing. Capacity scales on demand and the
first request after an idle period may be slow.</p>

<h2>7. Disclaimer and liability</h2>
<p>To the maximum extent permitted by law, we disclaim all warranties, express or
implied. Our aggregate liability arising from the Service is limited to the amounts
you paid us in the three months preceding the claim. We are not liable for indirect,
incidental or consequential damages.</p>

<h2>8. Changes and termination</h2>
<p>We may modify these Terms; continued use after a change constitutes acceptance.
Either party may terminate at any time. Sections 4, 5, 7 survive termination.</p>

<h2>9. Governing law</h2>
<p>These Terms are governed by the laws of {JURISDICTION}.</p>

<h2>10. Contact</h2>
<p><a href="mailto:{CONTACT}">{CONTACT}</a></p>
""",
)

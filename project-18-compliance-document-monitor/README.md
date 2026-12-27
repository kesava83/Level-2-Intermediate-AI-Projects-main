# 🛡️ Project 18 — Compliance Document Monitor

![Level](https://img.shields.io/badge/Level-Intermediate-blue)
![Industry](https://img.shields.io/badge/Industry-Legal%20%2F%20Compliance-darkblue)
![Stack](https://img.shields.io/badge/Stack-n8n%20%7C%20OpenAI%20%7C%20Notion%20%7C%20RSS-orange)

## 🧩 Business Problem
Compliance teams manually track dozens of regulatory RSS feeds and match new requirements against internal policies — a weekly task that often misses important updates. Regulatory bodies like the FCA, ICO, and SEC publish changes continuously; manually reviewing each publication, summarising key changes, and comparing them against company policy is a 4–6 hour weekly process that is both tedious and error-prone when analysts are overloaded.

## 🎯 Project Objective
Build an automated n8n workflow that:
- Monitors regulatory RSS feeds on a 24-hour schedule
- Summarises each regulatory update in structured bullet points using GPT-4o
- Identifies compliance gaps between new regulations and current policy
- Logs gap analysis reports directly to a Notion page for the compliance team

## 🏗 System Architecture

```mermaid
graph LR
    A[Schedule Trigger - every 24h] --> B[Read Regulatory RSS Feed]
    B --> C[GPT-4o: Summarise Regulation]
    C --> D[GPT-4o: Gap Analysis vs Current Policy]
    D --> E[Create Notion Report Block]
    E --> F[Compliance Team reviews in Notion]
```

## 🛠 Tech Stack
| Layer | Tool |
|---|---|
| Workflow Engine | n8n (self-hosted or cloud) |
| LLM | OpenAI GPT-4o (via n8n OpenAI node) |
| Data Source | RSS Feed (FCA, ICO, SEC, or any regulatory body) |
| Output | Notion (compliance team workspace) |
| Scheduling | n8n Schedule Trigger (cron-based, every 24h) |
| Prompts | Stored as `.txt` files in `prompts/` |

## 📁 Folder Structure
```
project-18-compliance-document-monitor/
├── n8n_workflow/
│   └── compliance_monitor.json      # Importable n8n workflow
├── prompts/
│   ├── summarise_regulation.txt     # System + user prompt for summarisation
│   └── gap_analysis.txt             # System + user prompt for gap analysis
├── policy_documents/
│   └── sample_gdpr_policy.txt       # Sample current company policy
├── sample_regulations/
│   └── sample_new_regulation.txt    # Sample new regulatory guidance
├── tests/
│   └── test_gap_analysis.py
└── README.md
```

## ⚙️ Setup

You need an n8n instance. The fastest way is n8n cloud at [app.n8n.cloud](https://app.n8n.cloud) (free trial available). Self-hosted via Docker also works:

```bash
docker run -it --rm --name n8n -p 5678:5678 n8nio/n8n
```

**Then:**
1. Open n8n at `http://localhost:5678`
2. Go to **Workflows → Import from File**
3. Import `n8n_workflow/compliance_monitor.json`
4. Configure credentials (see Usage below)

## 🚀 Usage
1. In n8n, add credentials:
   - **OpenAI**: API key from [platform.openai.com](https://platform.openai.com)
   - **Notion**: Integration token from [notion.so/my-integrations](https://www.notion.so/my-integrations) + share your target page with the integration
2. Set the `NOTION_PARENT_PAGE_ID` environment variable in n8n to your target Notion page ID
3. **Activate** the workflow — it will run every 24 hours automatically
4. Click **Execute Workflow** to test immediately without waiting for the schedule

---

## Step-by-Step Implementation Guide

This guide walks you through understanding, configuring, and extending the n8n compliance monitoring workflow. Follow each step in order.

---

### Step 1: Understand the n8n Workflow Approach

This project uses **n8n** instead of a Python script. This is a deliberate architectural choice worth understanding.

**What is n8n?** n8n is a visual workflow automation platform. You connect nodes (RSS reader, AI, Notion writer) in a canvas, and n8n handles scheduling, execution, retries, and credentials — without you writing boilerplate code.

**Why n8n over a Python cron job for this use case?**
- Native scheduling (no cron setup, no cloud server required)
- Pre-built nodes for RSS, OpenAI, and Notion — no OAuth code to write
- Visual debugging — see exactly which node succeeded or failed
- The workflow JSON is shareable: a colleague imports it in 30 seconds
- No Docker, no dependency management for the workflow itself

**When would you switch to Python?** When you need custom data transformations that n8n's Code node can't handle cleanly, or when the workflow logic is complex enough that a visual canvas becomes harder to maintain than code.

---

### Step 2: The Five Workflow Nodes

**Node 1: Schedule Trigger**
```json
{
  "parameters": {
    "rule": {"interval": [{"field": "hours", "hoursInterval": 24}]}
  },
  "name": "Schedule Trigger",
  "type": "n8n-nodes-base.scheduleTrigger"
}
```

This triggers the workflow automatically every 24 hours. In production you might run it more frequently (every 6 hours) for fast-moving regulatory environments, or less frequently (weekly) for stable ones.

**Why 24 hours?** Most regulatory bodies publish updates once daily at most. Polling more frequently wastes API credits without finding new content. The 24-hour window gives the compliance team one consolidated report per day rather than an alert every hour.

---

**Node 2: Read Regulatory RSS**
```json
{
  "parameters": {
    "url": "https://www.fca.org.uk/news/rss.xml"
  },
  "name": "Read Regulatory RSS",
  "type": "n8n-nodes-base.rssFeedRead"
}
```

This reads the FCA's RSS feed, which publishes new regulatory news, consultation papers, and policy statements. The node returns one item per RSS entry — title, description, link, published date.

**Why RSS over web scraping?** RSS is a stable, structured format — regulatory bodies intentionally maintain these feeds for programmatic consumption. Web scraping breaks when the page layout changes. RSS parsing is also much faster and lighter on their servers.

**To monitor multiple regulators:** Duplicate this node for ICO, SEC, EBA, or any other body with an RSS feed, then merge all streams before the summarisation node.

---

**Node 3: Summarise Regulation (GPT-4o)**

Uses the prompt from `prompts/summarise_regulation.txt`:
```
SYSTEM: You are a regulatory compliance expert.

USER: Summarise the following regulatory document.
Return 3-5 bullet points highlighting:
- New requirements introduced
- Changes to existing requirements
- Deadlines or effective dates
- Entities affected
- Penalties for non-compliance

Document:
{document_text}
```

**Why structured bullet points?** Free-form summaries vary in length and format — one might be 3 sentences, the next 15. Structured bullet points with specific categories (new requirements, deadlines, penalties) make every summary consistent and scannable. A compliance officer can review 10 summaries in 5 minutes when they follow the same format.

**Why separate the prompt into a `.txt` file?** Prompt engineering is iterative — you'll refine this prompt several times as you discover edge cases. Keeping it in a file means non-technical compliance team members can tweak the prompt without touching the workflow JSON.

---

**Node 4: Gap Analysis (GPT-4o)**

Uses the prompt from `prompts/gap_analysis.txt`:
```
SYSTEM: You are a compliance gap analyst.

USER: Compare the new regulation summary against the current policy and identify compliance gaps.

New Regulation Summary:
{regulation_summary}

Current Policy:
{current_policy}

Return valid JSON:
{
  "gaps": [
    {
      "requirement": "what the regulation requires",
      "current_policy": "what current policy says",
      "action_needed": "specific action to close the gap",
      "urgency": "high | medium | low",
      "deadline": "deadline if mentioned, else null"
    }
  ],
  "compliant_areas": ["areas already meeting the regulation"],
  "overall_risk": "high | medium | low"
}
```

**Why JSON output from the gap analysis?** Structured JSON enables downstream automation: you could add a node that filters for `urgency: "high"` gaps and sends a Slack alert immediately, while `low` gaps just get logged to Notion. If the output were free text, you'd need to parse it with another LLM call.

**Why `"action_needed"` as a required field?** A gap without a recommended action is just a problem statement. The `action_needed` field forces the LLM to suggest a concrete step, making the report immediately actionable for the compliance team.

---

**Node 5: Create Notion Report**
```json
{
  "parameters": {
    "resource": "block",
    "operation": "append",
    "pageId": "={{$env.NOTION_PARENT_PAGE_ID}}",
    "blockUi": {
      "blockValues": [
        {"type": "heading_2", "textContent": "Compliance Gap Analysis — {{$now.toISODate()}}"},
        {"type": "paragraph", "textContent": "{{$node['Gap Analysis'].json.message.content}}"}
      ]
    }
  }
}
```

**Why Notion for output?** Compliance teams already use Notion for policy documentation and audit trails. Writing directly to Notion means findings appear in the team's existing workspace with zero additional tooling. If the team used Confluence or SharePoint, you'd swap this node accordingly.

**Why `append` instead of `create`?** A single parent page accumulates all gap analysis reports in reverse-chronological order — each day's analysis appears as a new section below the previous ones. This creates an audit trail automatically: the compliance team can see how requirements changed over time and track which gaps were remediated.

---

### Step 3: Configure the Workflow in n8n

**3.1 — Import the workflow**

In n8n: Settings → Workflows → Import from File → select `n8n_workflow/compliance_monitor.json`

**3.2 — Set up OpenAI credential**

n8n: Credentials → New → OpenAI → paste your API key

**3.3 — Set up Notion credential**

1. Go to [notion.so/my-integrations](https://www.notion.so/my-integrations) → New Integration
2. Give it a name (e.g. "Compliance Monitor"), select your workspace
3. Copy the **Internal Integration Token**
4. In Notion: open your target page → Share → search for your integration name → Invite
5. Copy the page ID from the page URL (`notion.so/workspace/{PAGE_ID}`)
6. In n8n: Credentials → New → Notion API → paste the token
7. Set n8n environment variable `NOTION_PARENT_PAGE_ID` to your page ID

**3.4 — Test the workflow**

Click **Execute Workflow** → verify each node shows green → check Notion page for the new report block.

---

### Step 4: Understanding the Sample Policy Gap

The sample regulation (`sample_regulations/sample_new_regulation.txt`) introduces three new requirements:
1. **AI Transparency** — organisations must maintain an AI system register (NEW)
2. **Enhanced Data Portability** — response time reduced from 30 to 14 days (STRENGTHENED)
3. **Annual Processor Review** — now mandatory with documentation (STRENGTHENED)

The sample policy (`policy_documents/sample_gdpr_policy.txt`) has known gaps:
- No AI system register exists (gap for requirement 1)
- Data portability takes 30 days (gap for requirement 2)
- Annual processor review not yet implemented (gap for requirement 3)

Run the workflow against these samples to see a gap report appear in Notion with these exact findings.

---

### Step 5: Troubleshooting

| Error | Cause | Fix |
|---|---|---|
| RSS node returns empty | URL not reachable | Check internet access and test URL in browser |
| OpenAI node error 401 | Wrong API key | Re-enter credential in n8n |
| Notion node 403 Forbidden | Integration not added to page | In Notion: Share → invite your integration |
| Notion node 404 | Wrong page ID | Copy page ID from URL, not the page title |
| JSON parse error in gap analysis | GPT returned invalid JSON | Add error handling node after gap analysis; retry once |
| Workflow not triggering | Schedule not activated | Click the toggle to "Active" in the workflow header |

---

## 📊 Evaluation Rubric
| Criteria | Meets | Exceeds |
|---|---|---|
| Functionality | Workflow runs end-to-end, Notion report created | Identifies all 3 sample gaps correctly |
| Prompt Quality | Summary covers new requirements | Gap analysis produces JSON with urgency and action_needed |
| Architecture | 5 nodes connected in sequence | Multiple RSS feeds merged, filtered by urgency |
| Documentation | README + n8n import guide | Demo video showing Notion report being created |
| Business Framing | Problem stated | Compliance team hours saved per week quantified |

## 🎤 Interview Talking Points
1. Why use n8n instead of a Python cron job for this workflow?
2. Why does the gap analysis return JSON while the summarisation returns bullet points?
3. What would break if you removed the summarisation step and sent raw RSS content to gap analysis?
4. How would you monitor 20 different regulatory RSS feeds without duplicating nodes?
5. How would you add an escalation path for `urgency: "high"` gaps?

## ⏱ Time Estimate
| Mode | Time |
|---|---|
| Self-paced | 10–14 hours |
| Instructor-guided | 5–8 hours |

## 🚀 Bonus Extensions
- Add a Slack notification node for `urgency: "high"` gaps — alert the compliance officer immediately
- Extend to monitor 5+ regulatory feeds (FCA, ICO, SEC, EBA, ESMA) using n8n's Merge node
- Add a policy version comparison node — diff the current policy against the previous version to show what changed

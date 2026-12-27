# 📊 Project 20 — Automated Weekly Business Report Generator

![Level](https://img.shields.io/badge/Level-Intermediate-blue)
![Industry](https://img.shields.io/badge/Industry-Business%20%2F%20Analytics-green)
![Stack](https://img.shields.io/badge/Stack-n8n%20%7C%20OpenAI%20%7C%20HubSpot%20%7C%20Slack-orange)

## 🧩 Business Problem
Operations managers spend 2–3 hours every Monday morning manually compiling weekly business reports — pulling closed deals from HubSpot, sessions from Google Analytics, and other KPIs from disparate systems, then writing an executive summary. This is pure busywork: the data is always available, the format is always the same, and the interpretation follows predictable patterns. Automating this with an n8n workflow frees the operations team for actual analysis rather than data assembly.

## 🎯 Project Objective
Build an automated n8n workflow that:
- Triggers every Monday at 8am
- Fetches last week's closed deals from HubSpot CRM
- Fetches website traffic metrics from Google Analytics
- Aggregates the data and calculates KPIs (total revenue, deal count, traffic trends)
- Passes the aggregated data to GPT-4o for executive commentary
- Delivers the formatted report to a Slack channel or via email

## 🏗 System Architecture

```mermaid
graph LR
    A[Monday 8am Schedule] --> B[Fetch HubSpot Deals - closed this week]
    A --> C[Fetch Analytics Data - sessions, conversions]
    B --> D[Code Node: Aggregate - sum revenue, count deals]
    C --> D
    D --> E[GPT-4o: Executive Commentary]
    E --> F[Format Report - Markdown with data tables]
    F --> G[Send to Slack #weekly-reports]
```

## 🛠 Tech Stack
| Layer | Tool |
|---|---|
| Workflow Engine | n8n (self-hosted or cloud) |
| LLM | OpenAI GPT-4o (via n8n OpenAI node) |
| CRM | HubSpot (deals API) |
| Analytics | Google Analytics Data API (or sample JSON) |
| Delivery | Slack (or Send Email node) |
| Aggregation | n8n Code node (JavaScript) |
| Prompts | Stored in `prompts/executive_commentary.txt` |

## 📁 Folder Structure
```
project-20-automated-weekly-business-report-generator/
├── n8n_workflow/
│   └── weekly_report.json           # Importable n8n workflow
├── prompts/
│   └── executive_commentary.txt     # GPT-4o commentary prompt with placeholders
├── sample_data/
│   ├── hubspot_sample.json          # 3 fictional closed-won deals
│   └── analytics_sample.json        # Website traffic metrics for one week
├── tests/
│   └── test_report_logic.py
└── README.md
```

## ⚙️ Setup

You need an n8n instance. The fastest way is n8n cloud at [app.n8n.cloud](https://app.n8n.cloud) (free trial). Self-hosted via Docker:

```bash
docker run -it --rm --name n8n -p 5678:5678 n8nio/n8n
```

**Then:**
1. Open n8n at `http://localhost:5678`
2. Go to **Workflows → Import from File**
3. Import `n8n_workflow/weekly_report.json`
4. Configure credentials (see Usage below)

## 🚀 Usage
1. In n8n, add credentials:
   - **OpenAI**: API key from [platform.openai.com](https://platform.openai.com)
   - **HubSpot**: Private App token (needs CRM read scope)
   - **Slack**: Bot token + channel ID
2. Activate the workflow — it runs every Monday at 8am
3. Click **Execute Workflow** to generate an immediate test report

---

## Step-by-Step Implementation Guide

This guide walks through every node in the workflow and explains the design decisions. Follow each step to understand how to build or extend it.

---

### Step 1: Why n8n for a Business Report?

**The traditional approach:** A Python script running on a server via cron — you'd write `requests` calls to HubSpot and Google Analytics, calculate KPIs, call OpenAI, format markdown, and call Slack API. That's ~200 lines of code across multiple files, plus infrastructure to schedule and monitor it.

**The n8n approach:** Each of those steps is a node. HubSpot has a native n8n node — no OAuth code. Slack has a native node — no webhook code. The schedule is built in. The workflow JSON is version-controlled and shareable. A non-developer can read the canvas and understand the flow.

**When to switch to Python instead:** If the aggregation logic is very complex (multi-step statistical analysis, ML predictions), Python is cleaner. For straightforward KPI summation and text generation, n8n is faster to build and maintain.

---

### Step 2: The Monday 8am Schedule Trigger

```json
{
  "parameters": {
    "rule": {
      "interval": [{"field": "cronExpression", "expression": "0 8 * * 1"}]
    }
  },
  "name": "Monday 8am",
  "type": "n8n-nodes-base.scheduleTrigger"
}
```

The cron expression `0 8 * * 1` means: minute 0, hour 8, any day of month, any month, Monday (1). In plain English: 8:00am every Monday.

**Why 8am Monday?** Most businesses review weekly performance at the start of the week. By 8am, the report is ready in Slack before the first standup. If your team is in different timezones, adjust the hour accordingly — n8n schedules run in the server's local timezone.

**Why cron expression over the simpler "weekly" interval?** Cron gives you exact control over which day and hour. The simpler "run every 7 days" approach drifts if the server restarts — cron is anchor-based, always firing on Monday at 8am regardless of when the server last ran.

---

### Step 3: Fetch HubSpot Deals

```json
{
  "parameters": {
    "url": "https://api.hubapi.com/crm/v3/objects/deals/search",
    "method": "POST",
    "authentication": "predefinedCredentialType",
    "nodeCredentialType": "hubspotApi",
    "sendBody": true,
    "body": {
      "filterGroups": [{
        "filters": [
          {"propertyName": "dealstage", "operator": "EQ", "value": "closedwon"},
          {"propertyName": "closedate", "operator": "GTE", "value": "={{$now.minus(7, 'days').toMillis()}}"}
        ]
      }],
      "properties": ["dealname", "amount", "closedate", "dealstage"]
    }
  },
  "name": "Fetch HubSpot Deals"
}
```

**Why POST to the search endpoint instead of GET?** HubSpot's search API (`/crm/v3/objects/deals/search`) supports complex filters via POST body — filter by stage AND date range in one call. The simpler GET endpoint (`/crm/v3/objects/deals`) requires fetching all deals and filtering client-side, which is inefficient for large CRMs.

**Why `$now.minus(7, 'days').toMillis()`?** n8n's expression language gives you `$now` as the current timestamp. Subtracting 7 days and converting to milliseconds gives the exact Unix timestamp for "one week ago" — HubSpot's `closedate` filter expects milliseconds. This is always accurate regardless of when the workflow runs.

**Why filter by `closedwon` stage?** The report is about revenue generated, not pipeline. Deals in progress (open, negotiation) represent potential revenue. Only `closedwon` represents actual revenue that landed in the past week.

---

### Step 4: Fetch Analytics Data

```json
{
  "parameters": {
    "url": "https://analyticsdata.googleapis.com/v1beta/properties/{{$env.GA_PROPERTY_ID}}:runReport",
    "method": "POST",
    "authentication": "oAuth2",
    "sendBody": true,
    "body": {
      "dateRanges": [{"startDate": "7daysAgo", "endDate": "today"}],
      "metrics": [
        {"name": "sessions"}, {"name": "newUsers"}, {"name": "bounceRate"}
      ],
      "dimensions": [{"name": "pagePath"}]
    }
  },
  "name": "Fetch Analytics"
}
```

**For development/testing — use the sample JSON node instead:**

If you don't have GA4 access, replace this node with an n8n "Read Binary File" or "Code" node that reads `sample_data/analytics_sample.json` directly. The sample data has the same structure as a real GA4 response.

**Why include `pagePath` as a dimension?** Top pages by sessions is one of the most actionable metrics — it shows what content drives traffic and which pages convert visitors. Without it, you'd just know total sessions with no insight into what drove them.

---

### Step 5: The Aggregation Code Node

This is a JavaScript Code node that runs in n8n. It calculates KPIs from the raw API responses:

```javascript
// Runs in n8n Code node
const hubspotDeals = $node["Fetch HubSpot Deals"].json.results || [];
const analytics    = $node["Fetch Analytics"].json;

// Calculate revenue KPIs
const totalRevenue = hubspotDeals.reduce((sum, deal) => {
  return sum + parseFloat(deal.properties.amount || 0);
}, 0);
const dealCount = hubspotDeals.length;

// Format top pages
const topPages = (analytics.rows || [])
  .slice(0, 3)
  .map(row => `${row.dimensionValues[0].value}: ${row.metricValues[0].value} sessions`)
  .join(", ");

return [{
  json: {
    deal_count:    dealCount,
    total_revenue: totalRevenue.toFixed(2),
    new_users:     analytics.rows?.[0]?.metricValues?.[1]?.value || "N/A",
    sessions:      analytics.rows?.[0]?.metricValues?.[0]?.value || "N/A",
    bounce_rate:   analytics.rows?.[0]?.metricValues?.[2]?.value || "N/A",
    top_pages:     topPages,
    week_ending:   new Date().toISOString().split("T")[0],
  }
}];
```

**Why a Code node for aggregation?** n8n's built-in transformation nodes (Set, Merge) can manipulate fields, but they can't do arithmetic across array items like summing deal amounts. JavaScript's `reduce` is exactly the right tool. The Code node gives you full JavaScript power for custom business logic that doesn't fit a native node.

**Why `parseFloat(deal.properties.amount || 0)`?** HubSpot returns numeric values as strings in the CRM API. Adding string "25000" + string "1188" gives "250001188" in JavaScript without the explicit float conversion. This is a silent data type bug that would produce obviously wrong revenue figures — `parseFloat` prevents it.

---

### Step 6: The GPT-4o Commentary Node

This uses the prompt from `prompts/executive_commentary.txt`:

```
SYSTEM: You are a business analyst writing a concise weekly report for the executive team.
Be direct. Use numbers. Highlight what changed and what action is recommended.

USER: Generate a 3-paragraph executive summary for the week ending {week_ending}.

Sales Performance:
- Closed deals: {deal_count}
- Total revenue: £{total_revenue}

Website Traffic:
- Sessions: {sessions}
- New users: {new_users}
- Bounce rate: {bounce_rate}
- Top pages: {top_pages}

Paragraph 1: Sales performance (mention revenue and deal count, note if exceptional or below expectations)
Paragraph 2: Website traffic highlights (top pages, new user growth, bounce rate interpretation)
Paragraph 3: 2-3 recommended actions for the coming week based on this data
```

**Why GPT-4o for commentary rather than a template?** A static template would produce: "This week we closed 3 deals for £26,536." That's accurate but adds no value — the table already shows that number. GPT-4o contextualises: "Revenue of £26,536 represents a strong close rate given 3 deals, led by the Acme Corp enterprise deal at £25,000 which anchors the week's total. Consider..." — that's an interpretation, which is what executives actually need.

**Why store the prompt in `prompts/executive_commentary.txt`?** The executive team may want to adjust what the AI focuses on — one week they might want more emphasis on new user acquisition, another week on conversion rates. Having the prompt in a separate file means the business analyst can edit the reporting focus without touching the workflow JSON.

**Why 3 paragraphs specifically?** Executive summaries that are too short lose nuance; too long lose attention. 3 paragraphs (sales, traffic, actions) is a proven structure for weekly operational reports — it forces prioritisation and produces consistent, comparable reports week over week.

---

### Step 7: Slack Delivery Node

```json
{
  "parameters": {
    "resource": "message",
    "operation": "post",
    "channel": "={{$env.SLACK_CHANNEL_ID}}",
    "text": "📊 *Weekly Business Report — {{$now.toFormat('dd MMM yyyy')}}*\n\n{{$node['Generate Commentary'].json.message.content}}"
  },
  "name": "Send to Slack"
}
```

**Why Slack instead of email?** Slack is where the team already monitors notifications. A report in Slack gets seen and reacted to (thumbs up, comments, thread discussions) immediately. Email requires checking another tool and tends to get buried. If your team prefers email, swap to n8n's Send Email node with the same message content.

**Why include the date in the Slack message header?** Reports accumulate in the channel. In 3 months, you'll scroll back and want to find a specific week's report quickly. Dating the header makes every report individually identifiable without opening it.

---

### Step 8: Run and Test

```bash
# In n8n: click Execute Workflow to run immediately
# Check Slack #weekly-reports channel for the generated report
```

**Verify using sample data first:**

In n8n, replace the HubSpot and Analytics nodes with Code nodes that return the sample JSON:
- `sample_data/hubspot_sample.json` → 3 deals, total £26,536
- `sample_data/analytics_sample.json` → 12,450 sessions, 47 trial signups

Expected report excerpt: "This week closed 3 deals totalling £26,536.00, anchored by the Acme Corp enterprise deal at £25,000..."

Run tests:
```bash
pytest tests/test_report_logic.py -v
```

---

### Step 9: Troubleshooting

| Error | Cause | Fix |
|---|---|---|
| HubSpot 401 Unauthorized | Invalid Private App token | Regenerate token in HubSpot → Account Settings → Private Apps |
| HubSpot 403 Forbidden | Token missing CRM scope | Ensure `crm.objects.deals.read` scope is enabled |
| Revenue showing £0 | `amount` field is null in HubSpot | Check deal records have `amount` populated — filter to only deals with amount set |
| Revenue wrong (concatenated) | String addition instead of float | Confirm `parseFloat()` is used in aggregation |
| Slack message not appearing | Bot not in target channel | In Slack: `/invite @YourBotName` in the channel |
| OpenAI node timeout | Large deal list exceeds context | Limit HubSpot results to top 50 deals in filter |
| Workflow not triggering on schedule | Workflow inactive | Toggle "Active" switch in n8n workflow header |

---

## 📊 Evaluation Rubric
| Criteria | Meets | Exceeds |
|---|---|---|
| Functionality | Report generated and delivered to Slack | Correct KPIs, commentary adds interpretation beyond raw data |
| Workflow Design | 7 nodes connected correctly | Code node handles edge cases (null amounts, empty deal list) |
| Prompt Quality | 3-paragraph structure followed | Commentary references specific numbers and recommends actions |
| Architecture | Schedule + HubSpot + Analytics + OpenAI + Slack | Sample data fallback, prompt in separate file |
| Documentation | README + n8n import guide | Demo video showing Slack message arrive |
| Business Framing | Problem stated | Operations manager time saved per week quantified |

## 🎤 Interview Talking Points
1. Why use n8n instead of a Python cron script for this workflow?
2. Why does the aggregation use a Code node rather than n8n's native Set/Merge nodes?
3. Why does the `amount` field need `parseFloat()` — what would happen without it?
4. Why does the report use 3 paragraphs — what does structure do for executive communication?
5. How would you add week-over-week comparison so the report notes whether revenue went up or down?

## ⏱ Time Estimate
| Mode | Time |
|---|---|
| Self-paced | 10–14 hours |
| Instructor-guided | 5–8 hours |

## 🚀 Bonus Extensions
- Add week-over-week comparison by fetching the previous week's HubSpot data and computing % change
- Add PDF report generation via n8n's HTML-to-PDF node and attach it to the Slack message
- Extend to pull Stripe subscription data alongside HubSpot for a combined MRR + new deals view

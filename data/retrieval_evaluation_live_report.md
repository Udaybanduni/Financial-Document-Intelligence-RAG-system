# Live Retrieval Quality Evaluation Report: Stage 4

**Date**: 2026-10-03 | **Corpus**: 13,390 chunks (11 SEC Form 10-K filings) | **Queries Evaluated**: 22

## 1. Aggregate Retrieval Performance Metrics

| Retrieval Mode | Hit@1 | Hit@3 | Hit@5 | MRR | Mean Rel Score (0–3) | Wrong-Company % | Wrong-Year % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dense Only** | 59.1% | 72.7% | 77.3% | **0.6530** | 1.65 / 3.0 | 15.4% | 55.5% |
| **BM25 Only** | 72.7% | 77.3% | 81.8% | **0.7515** | 1.66 / 3.0 | 20.9% | 62.7% |
| **Hybrid / RRF (α=0.5)** | 59.1% | 68.2% | 86.4% | **0.6720** | 1.62 / 3.0 | 17.3% | 56.4% |
| **Hybrid + Reranker (CrossEncoder)** | 68.2% | 77.3% | 86.4% | **0.7500** | 1.80 / 3.0 | 18.2% | 54.5% |

## 2. Reranker Top-1 Rank Shift Audit

Inspects all cases where Cross-Encoder reranking changed the Rank 1 result from Hybrid/RRF:

| Query ID | Query | Hybrid Rank-1 (Grade) | Reranked Rank-1 (Grade) | Nature of Shift |
| :--- | :--- | :--- | :--- | :--- |
| **Q01** | *What was Apple's total net sales in 2023...* | `apple_2023_p23_c061` (3/3) | `apple_2024_p51_c123` (3/3, orig #4) | **Equivalent relevance alternative promoted** |
| **Q03** | *What was Amazon AWS net sales in 2024?...* | `amazon_2024_p1_c001` (2/3) | `amazon_2025_p68_c175` (3/3, orig #7) | **Correct improvement (higher relevance promoted)** |
| **Q05** | *What risks does Tesla identify regarding...* | `tesla_2024_p27_c048` (2/3) | `tesla_2024_p16_c022` (3/3, orig #12) | **Correct improvement (higher relevance promoted)** |
| **Q06** | *What was Alphabet's Google Services oper...* | `alphabet_2024_p87_c213` (2/3) | `alphabet_2026_p38_c104` (3/3, orig #5) | **Correct improvement (higher relevance promoted)** |
| **Q07** | *What was JPMorgan Chase's net interest i...* | `jpmorgan_2024_p288_c751` (0/3) | `jpmorgan_2026_p317_c799` (2/3, orig #11) | **Correct improvement (higher relevance promoted)** |
| **Q08** | *What was Microsoft's diluted EPS?...* | `jpmorgan_2025_p297_c725` (0/3) | `microsoft_2026_p38_c092` (2/3, orig #5) | **Correct improvement (higher relevance promoted)** |
| **Q09** | *What were Apple's Services net sales?...* | `apple_2024_p6_c010` (0/3) | `apple_2023_p38_c087` (3/3, orig #8) | **Correct improvement (higher relevance promoted)** |
| **Q10** | *What operating margin did Alphabet repor...* | `alphabet_2024_p87_c213` (1/3) | `alphabet_2026_p38_c104` (1/3, orig #6) | **Equivalent relevance alternative promoted** |
| **Q11** | *Walmart total revenue and eCommerce net ...* | `walmart_2025_p66_c141` (3/3) | `walmart_2024_p69_c146` (2/3, orig #5) | **Incorrect promotion (less relevant chunk promoted)** |
| **Q12** | *Tesla automotive gross margin excluding ...* | `tesla_2026_p41_c108` (3/3) | `tesla_2024_p87_c161` (1/3, orig #5) | **Incorrect promotion (less relevant chunk promoted)** |
| **Q13** | *Meta advertising revenue and Family of A...* | `meta_2025_p8_c014` (3/3) | `meta_2026_p75_c209` (3/3, orig #3) | **Equivalent relevance alternative promoted** |
| **Q14** | *Coca-Cola net operating revenues and org...* | `cocacola_2024_p82_c166` (1/3) | `cocacola_2024_p105_c219` (1/3, orig #13) | **Equivalent relevance alternative promoted** |
| **Q15** | *Berkshire Hathaway insurance underwritin...* | `berkshire_2026_p38_c112` (3/3) | `berkshire_2025_p36_c106` (3/3, orig #3) | **Equivalent relevance alternative promoted** |
| **Q17** | *Note 9 Income Taxes effective tax rate r...* | `cocacola_2024_p163_c336` (0/3) | `walmart_2023_p73_c204` (0/3, orig #3) | **Equivalent relevance alternative promoted** |
| **Q18** | *Provision for credit losses and nonperfo...* | `jpmorgan_2025_p57_c154` (3/3) | `jpmorgan_2026_p50_c141` (3/3, orig #3) | **Equivalent relevance alternative promoted** |
| **Q20** | *$211,915 million net sales...* | `apple_2023_p38_c087` (0/3) | `apple_2023_p31_c074` (0/3, orig #5) | **Equivalent relevance alternative promoted** |
| **Q21** | *Consolidated Statements of Cash Flows op...* | `alphabet_2025_p50_c133` (1/3) | `jpmorgan_2026_p61_c162` (0/3, orig #9) | **Incorrect promotion (less relevant chunk promoted)** |

## 3. Query-by-Query Evaluation Breakdown (22 Queries)

### Q01: "What was Apple's total net sales in 2023?"
- **Category**: Revenue / Exact Numerical | **Target**: Apple (2023)
- **Dense vs BM25 Top-5 Overlap**: 2 chunks (Jaccard: 0.25)
- **Reranker Shift**: Equivalent relevance alternative promoted

| Mode | Rank | Chunk ID | Company | FY | Grade | Preview |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| Dense | 1 | `apple_2023_p23_c061` | Apple | 2023 | **3/3** | accounted for more than the entire year-over-year decrease in total net sales, which consi... |
| BM25 | 1 | `apple_2023_p50_c116` | Apple | 2023 | **3/3** | $  137,006  Research and development expense  (29,915)  (26,251)  (21,914)  Other corporat... |
| Hybrid | 1 | `apple_2023_p23_c061` | Apple | 2023 | **3/3** | accounted for more than the entire year-over-year decrease in total net sales, which consi... |
| Rerank | 1 | `apple_2024_p51_c123` | Apple | 2024 | **3/3** | 2024  2023  2022  Net sales:  U.S.  $  142,196  $  138,573  $  147,859  China  66,952  72,... |

### Q02: "What was Microsoft's Azure revenue growth in 2024?"
- **Category**: Cloud / AWS | **Target**: Microsoft (2024)
- **Dense vs BM25 Top-5 Overlap**: 2 chunks (Jaccard: 0.25)
- **Reranker Shift**: No shift (identical Top-1)

| Mode | Rank | Chunk ID | Company | FY | Grade | Preview |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| Dense | 1 | `microsoft_2025_p36_c082` | Microsoft | 2025 | **3/3** | licensing and supporting an array of software products; delivering relevant online adverti... |
| BM25 | 1 | `microsoft_2025_p38_c087` | Microsoft | 2025 | **2/3** | commercial metrics allow management and investors to assess the overall health of our comm... |
| Hybrid | 1 | `microsoft_2025_p36_c082` | Microsoft | 2025 | **3/3** | licensing and supporting an array of software products; delivering relevant online adverti... |
| Rerank | 1 | `microsoft_2025_p36_c082` | Microsoft | 2025 | **3/3** | licensing and supporting an array of software products; delivering relevant online adverti... |

### Q03: "What was Amazon AWS net sales in 2024?"
- **Category**: Cloud / AWS | **Target**: Amazon (2024)
- **Dense vs BM25 Top-5 Overlap**: 0 chunks (Jaccard: 0.0)
- **Reranker Shift**: Correct improvement (higher relevance promoted)

| Mode | Rank | Chunk ID | Company | FY | Grade | Preview |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| Dense | 1 | `amazon_2024_p1_c001` | Amazon | 2024 | **2/3** | A N N U A L R E P O R T 2 0 2 4  Dear Shareholders:  2024 was a strong year for Amazon.  O... |
| BM25 | 1 | `amazon_2024_p35_c094` | Amazon | 2024 | **3/3** | bodies are contributing to changing interest rates and significant capital market volatili... |
| Hybrid | 1 | `amazon_2024_p1_c001` | Amazon | 2024 | **2/3** | A N N U A L R E P O R T 2 0 2 4  Dear Shareholders:  2024 was a strong year for Amazon.  O... |
| Rerank | 1 | `amazon_2025_p68_c175` | Amazon | 2024 | **3/3** | Year Ended December 31,  2022  2023  2024  Net Sales:  Online stores (1)  $  220,004  $  2... |

### Q04: "What was NVIDIA Data Center revenue in fiscal 2025?"
- **Category**: Segment / Revenue | **Target**: Nvidia (2025)
- **Dense vs BM25 Top-5 Overlap**: 2 chunks (Jaccard: 0.25)
- **Reranker Shift**: No shift (identical Top-1)

| Mode | Rank | Chunk ID | Company | FY | Grade | Preview |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| Dense | 1 | `nvidia_2023_p39_c107` | Nvidia | 2023 | **2/3** | Cash, cash equivalents and marketable securities were $13.30 billion.  During ?scal year 2... |
| BM25 | 1 | `nvidia_2024_p37_c121` | Nvidia | 2024 | **2/3** | Operating expenses increased for ?scal year 2024, driven by growth in employees and compen... |
| Hybrid | 1 | `nvidia_2024_p37_c121` | Nvidia | 2024 | **2/3** | Operating expenses increased for ?scal year 2024, driven by growth in employees and compen... |
| Rerank | 1 | `nvidia_2024_p37_c121` | Nvidia | 2024 | **2/3** | Operating expenses increased for ?scal year 2024, driven by growth in employees and compen... |

### Q05: "What risks does Tesla identify regarding battery supply?"
- **Category**: Risk Factors | **Target**: Tesla (2024)
- **Dense vs BM25 Top-5 Overlap**: 1 chunks (Jaccard: 0.1111)
- **Reranker Shift**: Correct improvement (higher relevance promoted)

| Mode | Rank | Chunk ID | Company | FY | Grade | Preview |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| Dense | 1 | `tesla_2023_p25_c046` | Tesla | 2023 | **2/3** | compliance with regulatory requirements in various jurisdictions applicable to the sale, i... |
| BM25 | 1 | `tesla_2026_p7_c011` | Tesla | 2025 | **2/3** | functionality that may relieve drivers of many tedious and potentially dangerous aspects o... |
| Hybrid | 1 | `tesla_2024_p27_c048` | Tesla | 2024 | **2/3** | authorized professionals. If we experience delays in adding servicing capacity or servicin... |
| Rerank | 1 | `tesla_2024_p16_c022` | Tesla | 2024 | **3/3** | As is the case for some automotive companies, some of our procured components and systems ... |

### Q06: "What was Alphabet's Google Services operating income?"
- **Category**: Operating Income | **Target**: Alphabet (2024)
- **Dense vs BM25 Top-5 Overlap**: 0 chunks (Jaccard: 0.0)
- **Reranker Shift**: Correct improvement (higher relevance promoted)

| Mode | Rank | Chunk ID | Company | FY | Grade | Preview |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| Dense | 1 | `alphabet_2026_p38_c104` | Alphabet | 2025 | **3/3** | $  112,390  $  129,039  Alphabet-level activities primarily reflect expenses related to ou... |
| BM25 | 1 | `alphabet_2024_p6_c012` | Alphabet | 2023 | **2/3** | in moonshots. It led us to be a pioneer in the development of AI and, since 2016, an AI-?r... |
| Hybrid | 1 | `alphabet_2024_p87_c213` | Alphabet | 2023 | **2/3** | 85.  Note 15. Information about Segments and Geographic Areas  We report our segment resul... |
| Rerank | 1 | `alphabet_2026_p38_c104` | Alphabet | 2025 | **3/3** | $  112,390  $  129,039  Alphabet-level activities primarily reflect expenses related to ou... |

### Q07: "What was JPMorgan Chase's net interest income?"
- **Category**: Net Interest Income | **Target**: jpMorgan (2024)
- **Dense vs BM25 Top-5 Overlap**: 0 chunks (Jaccard: 0.0)
- **Reranker Shift**: Correct improvement (higher relevance promoted)

| Mode | Rank | Chunk ID | Company | FY | Grade | Preview |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| Dense | 1 | `jpmorgan_2024_p175_c458` | jpMorgan | 2023 | **1/3** | based on the underlying contractual rate. Refer to Note 7 for  further information.  Reven... |
| BM25 | 1 | `jpmorgan_2024_p19_c057` | jpMorgan | 2023 | **2/3** | net charge-offs due to higher financing costs for clients  ? the loss of deposits, particu... |
| Hybrid | 1 | `jpmorgan_2024_p288_c751` | jpMorgan | 2023 | **0/3** | Note 25 ? Income taxes  JPMorgan Chase and its eligible subsidiaries file a consolidated  ... |
| Rerank | 1 | `jpmorgan_2026_p317_c799` | jpMorgan | 2025 | **2/3** | Net interest income  90,856  Net income  48,665  314  Supplementary Information: Distribut... |

### Q08: "What was Microsoft's diluted EPS?"
- **Category**: EPS | **Target**: Microsoft (2024)
- **Dense vs BM25 Top-5 Overlap**: 2 chunks (Jaccard: 0.25)
- **Reranker Shift**: Correct improvement (higher relevance promoted)

| Mode | Rank | Chunk ID | Company | FY | Grade | Preview |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| Dense | 1 | `microsoft_2026_p38_c092` | Microsoft | 2026 | **2/3** | 22%  Adjusted diluted earnings per share (non-GAAP)  17.28  14.13  22%  Adjusted net incom... |
| BM25 | 1 | `jpmorgan_2025_p297_c725` | jpMorgan | 2024 | **0/3** | Note 23 ? Earnings per share  Basic earnings per share (?EPS?) is calculated using the two... |
| Hybrid | 1 | `jpmorgan_2025_p297_c725` | jpMorgan | 2024 | **0/3** | Note 23 ? Earnings per share  Basic earnings per share (?EPS?) is calculated using the two... |
| Rerank | 1 | `microsoft_2026_p38_c092` | Microsoft | 2026 | **2/3** | 22%  Adjusted diluted earnings per share (non-GAAP)  17.28  14.13  22%  Adjusted net incom... |

### Q09: "What were Apple's Services net sales?"
- **Category**: Segment Information | **Target**: Apple (2024)
- **Dense vs BM25 Top-5 Overlap**: 0 chunks (Jaccard: 0.0)
- **Reranker Shift**: Correct improvement (higher relevance promoted)

| Mode | Rank | Chunk ID | Company | FY | Grade | Preview |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| Dense | 1 | `apple_2024_p27_c068` | Apple | 2024 | **3/3** | 200,583  (2) %  $  205,489  Mac  29,984  2 %  29,357  (27) %  40,177  iPad  26,694  (6) % ... |
| BM25 | 1 | `apple_2024_p6_c010` | Apple | 2024 | **0/3** | The Company also o?ers digital content through subscription-based services, including Appl... |
| Hybrid | 1 | `apple_2024_p6_c010` | Apple | 2024 | **0/3** | The Company also o?ers digital content through subscription-based services, including Appl... |
| Rerank | 1 | `apple_2023_p38_c087` | Apple | 2023 | **3/3** | Net sales disaggregated by significant products and services for 2023, 2022 and 2021 were ... |

### Q10: "What operating margin did Alphabet report for Google Services?"
- **Category**: Gross Margin / Operating Margin | **Target**: Alphabet (2024)
- **Dense vs BM25 Top-5 Overlap**: 0 chunks (Jaccard: 0.0)
- **Reranker Shift**: Equivalent relevance alternative promoted

| Mode | Rank | Chunk ID | Company | FY | Grade | Preview |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| Dense | 1 | `alphabet_2025_p41_c110` | Alphabet | 2024 | **1/3** | The following table presents segment operating income (loss) (in millions).  Year Ended De... |
| BM25 | 1 | `alphabet_2026_p30_c085` | Alphabet | 2025 | **2/3** | ITEM 7.  MANAGEMENT?S DISCUSSION AND ANALYSIS OF FINANCIAL CONDITION AND RESULTS OF OPERAT... |
| Hybrid | 1 | `alphabet_2024_p87_c213` | Alphabet | 2023 | **1/3** | 85.  Note 15. Information about Segments and Geographic Areas  We report our segment resul... |
| Rerank | 1 | `alphabet_2026_p38_c104` | Alphabet | 2025 | **1/3** | $  112,390  $  129,039  Alphabet-level activities primarily reflect expenses related to ou... |

### Q11: "Walmart total revenue and eCommerce net sales growth in fiscal 2025"
- **Category**: Revenue / eCommerce | **Target**: Walmart (2025)
- **Dense vs BM25 Top-5 Overlap**: 2 chunks (Jaccard: 0.25)
- **Reranker Shift**: Incorrect promotion (less relevant chunk promoted)

| Mode | Rank | Chunk ID | Company | FY | Grade | Preview |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| Dense | 1 | `walmart_2025_p66_c141` | Walmart | 2025 | **3/3** | of 4.8% and 5.5% for fiscal 2025 and 2024, respectively. Comparable sales in fiscal 2025 w... |
| BM25 | 1 | `walmart_2025_p58_c125` | Walmart | 2025 | **3/3** | differences when compared to comparable sales using the retail calendar. We report on comp... |
| Hybrid | 1 | `walmart_2025_p66_c141` | Walmart | 2025 | **3/3** | of 4.8% and 5.5% for fiscal 2025 and 2024, respectively. Comparable sales in fiscal 2025 w... |
| Rerank | 1 | `walmart_2024_p69_c146` | Walmart | 2024 | **2/3** | Unit counts at period end  4,615  4,717  4,742  Retail square feet at period end  699  702... |

### Q12: "Tesla automotive gross margin excluding regulatory credits in 2024"
- **Category**: Gross Margin | **Target**: Tesla (2024)
- **Dense vs BM25 Top-5 Overlap**: 1 chunks (Jaccard: 0.1111)
- **Reranker Shift**: Incorrect promotion (less relevant chunk promoted)

| Mode | Rank | Chunk ID | Company | FY | Grade | Preview |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| Dense | 1 | `tesla_2026_p61_c147` | Tesla | 2025 | **1/3** | ended December 31, 2025 and 2024. We have elected the practical expedient to omit disclosu... |
| BM25 | 1 | `tesla_2026_p43_c111` | Tesla | 2025 | **3/3** | costs associated with providing automotive insurance, and costs associated with our part s... |
| Hybrid | 1 | `tesla_2026_p41_c108` | Tesla | 2025 | **3/3** | mix and higher customer incentives such as attractive financing options.  Automotive regul... |
| Rerank | 1 | `tesla_2024_p87_c161` | Tesla | 2024 | **1/3** | Deferred revenue related to sales of automotive regulatory credits was immaterial as of De... |

### Q13: "Meta advertising revenue and Family of Apps segment performance in 2024"
- **Category**: Segment / Advertising | **Target**: Meta (2024)
- **Dense vs BM25 Top-5 Overlap**: 2 chunks (Jaccard: 0.25)
- **Reranker Shift**: Equivalent relevance alternative promoted

| Mode | Rank | Chunk ID | Company | FY | Grade | Preview |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| Dense | 1 | `meta_2026_p75_c210` | Meta | 2025 | **3/3** | addition, the online commerce vertical was the largest contributor to the increase in adve... |
| BM25 | 1 | `meta_2025_p8_c014` | Meta | 2024 | **3/3** | the systems that rank content in our apps, our discovery engine that recommends relevant c... |
| Hybrid | 1 | `meta_2025_p8_c014` | Meta | 2024 | **3/3** | the systems that rank content in our apps, our discovery engine that recommends relevant c... |
| Rerank | 1 | `meta_2026_p75_c209` | Meta | 2025 | **3/3** | 3 %  13 %  Total revenue  $  200,966  $  164,501  $  134,902  22 %  22 %  Family of Apps  ... |

### Q14: "Coca-Cola net operating revenues and organic revenue growth in 2023"
- **Category**: Revenue / Organic Growth | **Target**: CocaCola (2023)
- **Dense vs BM25 Top-5 Overlap**: 0 chunks (Jaccard: 0.0)
- **Reranker Shift**: Equivalent relevance alternative promoted

| Mode | Rank | Chunk ID | Company | FY | Grade | Preview |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| Dense | 1 | `cocacola_2023_p80_c164` | CocaCola | 2023 | **3/3** | sports, coffee and tea as well as juice, value-added dairy and plant-based beverages.  Uni... |
| BM25 | 1 | `berkshire_2024_p52_c151` | Berkshire | 2023 | **0/3** | Technologies, Medical, Metal Services and Crane Services groups generated higher revenues ... |
| Hybrid | 1 | `cocacola_2024_p82_c166` | CocaCola | 2024 | **1/3** | After considering the impact of structural changes, unit case volume for Bottling Investme... |
| Rerank | 1 | `cocacola_2024_p105_c219` | CocaCola | 2024 | **1/3** | 105/210  THE COCA-COLA COMPANY AND SUBSIDIARIES  CONSOLIDATED STATEMENTS OF INCOME  (In mi... |

### Q15: "Berkshire Hathaway insurance underwriting earnings and investment income"
- **Category**: Segment / Insurance | **Target**: Berkshire (2024)
- **Dense vs BM25 Top-5 Overlap**: 0 chunks (Jaccard: 0.0)
- **Reranker Shift**: Equivalent relevance alternative promoted

| Mode | Rank | Chunk ID | Company | FY | Grade | Preview |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| Dense | 1 | `berkshire_2026_p43_c127` | Berkshire | 2025 | **1/3** | The income earned on the cash and investments from capital distributed to Berkshire is inc... |
| BM25 | 1 | `berkshire_2024_p39_c114` | Berkshire | 2023 | **2/3** | Insurance?), and reinsurance businesses through Transatlantic Reinsurance Company and affi... |
| Hybrid | 1 | `berkshire_2026_p38_c112` | Berkshire | 2025 | **3/3** | the accompanying Consolidated Financial Statements.  After-tax other earnings include inve... |
| Rerank | 1 | `berkshire_2025_p36_c106` | Berkshire | 2024 | **3/3** | Item 7. Management?s Discussion and Analysis of Financial Condition and Results of Operati... |

### Q16: "What was Apple's total research and development expense in fiscal 2023?"
- **Category**: Operating Expense | **Target**: Apple (2023)
- **Dense vs BM25 Top-5 Overlap**: 1 chunks (Jaccard: 0.1111)
- **Reranker Shift**: No shift (identical Top-1)

| Mode | Rank | Chunk ID | Company | FY | Grade | Preview |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| Dense | 1 | `apple_2023_p23_c061` | Apple | 2023 | **0/3** | accounted for more than the entire year-over-year decrease in total net sales, which consi... |
| BM25 | 1 | `apple_2023_p50_c116` | Apple | 2023 | **3/3** | $  137,006  Research and development expense  (29,915)  (26,251)  (21,914)  Other corporat... |
| Hybrid | 1 | `apple_2023_p50_c116` | Apple | 2023 | **3/3** | $  137,006  Research and development expense  (29,915)  (26,251)  (21,914)  Other corporat... |
| Rerank | 1 | `apple_2023_p50_c116` | Apple | 2023 | **3/3** | $  137,006  Research and development expense  (29,915)  (26,251)  (21,914)  Other corporat... |

### Q17: "Note 9 Income Taxes effective tax rate reconciliation for Amazon"
- **Category**: SEC Note-specific | **Target**: Amazon (2024)
- **Dense vs BM25 Top-5 Overlap**: 0 chunks (Jaccard: 0.0)
- **Reranker Shift**: Equivalent relevance alternative promoted

| Mode | Rank | Chunk ID | Company | FY | Grade | Preview |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| Dense | 1 | `amazon_2024_p77_c197` | Amazon | 2024 | **0/3** | matter. We believe the LTA?s position is without merit, we intend to defend ourselves vigo... |
| BM25 | 1 | `walmart_2023_p73_c204` | Walmart | 2023 | **0/3** | $  38,840  $  38,169  $  37,667  $  42,381  Note 9. Taxes  The components of income before... |
| Hybrid | 1 | `cocacola_2024_p163_c336` | CocaCola | 2024 | **0/3** | December 31, 2024, 2023 and 2022, respectively. In addition, our effective tax rate reflec... |
| Rerank | 1 | `walmart_2023_p73_c204` | Walmart | 2023 | **0/3** | $  38,840  $  38,169  $  37,667  $  42,381  Note 9. Taxes  The components of income before... |

### Q18: "Provision for credit losses and nonperforming loans at JPMorgan Chase in 2024"
- **Category**: Credit Loss / Banking | **Target**: jpMorgan (2024)
- **Dense vs BM25 Top-5 Overlap**: 0 chunks (Jaccard: 0.0)
- **Reranker Shift**: Equivalent relevance alternative promoted

| Mode | Rank | Chunk ID | Company | FY | Grade | Preview |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| Dense | 1 | `jpmorgan_2025_p53_c145` | jpMorgan | 2024 | **3/3** | 293,723  Credit quality metrics  Allowances for credit losses  $  26,866  $  24,765  $  22... |
| BM25 | 1 | `jpmorgan_2026_p50_c141` | jpMorgan | 2025 | **3/3** | factors were partially offset by FDIC special assessment  accrual releases of $763 million... |
| Hybrid | 1 | `jpmorgan_2025_p57_c154` | jpMorgan | 2024 | **3/3** | banking fees, and lower net investment securities losses in  Treasury and CIO.  The prior ... |
| Rerank | 1 | `jpmorgan_2026_p50_c141` | jpMorgan | 2025 | **3/3** | factors were partially offset by FDIC special assessment  accrual releases of $763 million... |

### Q19: "Nvidia gross margin percentage and Blackwell architecture Hopper GPU demand"
- **Category**: Gross Margin / Hardware | **Target**: Nvidia (2025)
- **Dense vs BM25 Top-5 Overlap**: 0 chunks (Jaccard: 0.0)
- **Reranker Shift**: No shift (identical Top-1)

| Mode | Rank | Chunk ID | Company | FY | Grade | Preview |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| Dense | 1 | `nvidia_2026_p7_c019` | Nvidia | 2026 | **2/3** | In ?scal year 2025, we announced the NVIDIA Blackwell GeForce RTX 50 Series family of desk... |
| BM25 | 1 | `nvidia_2025_p37_c120` | Nvidia | 2025 | **2/3** | Item 7. Management's Discussion and Analysis of Financial Condition and Results of Operati... |
| Hybrid | 1 | `nvidia_2025_p37_c120` | Nvidia | 2025 | **2/3** | Item 7. Management's Discussion and Analysis of Financial Condition and Results of Operati... |
| Rerank | 1 | `nvidia_2025_p37_c120` | Nvidia | 2025 | **2/3** | Item 7. Management's Discussion and Analysis of Financial Condition and Results of Operati... |

### Q20: "$211,915 million net sales"
- **Category**: Exact Numerical | **Target**: Microsoft (2023)
- **Dense vs BM25 Top-5 Overlap**: 0 chunks (Jaccard: 0.0)
- **Reranker Shift**: Equivalent relevance alternative promoted

| Mode | Rank | Chunk ID | Company | FY | Grade | Preview |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| Dense | 1 | `apple_2023_p38_c087` | Apple | 2023 | **0/3** | Net sales disaggregated by significant products and services for 2023, 2022 and 2021 were ... |
| BM25 | 1 | `microsoft_2023_p94_c197` | Microsoft | 2023 | **3/3** | 63,364 $  53,915  Intelligent Cloud  87,907  74,965  59,728  More Personal Computing  54,7... |
| Hybrid | 1 | `apple_2023_p38_c087` | Apple | 2023 | **0/3** | Net sales disaggregated by significant products and services for 2023, 2022 and 2021 were ... |
| Rerank | 1 | `apple_2023_p31_c074` | Apple | 2023 | **0/3** | Net sales:  Products  $  298,085  $  316,199  $  297,392  Services  85,200  78,129  68,425... |

### Q21: "Consolidated Statements of Cash Flows operating cash flows for Alphabet in 2024"
- **Category**: Financial Statements / Cash Flows | **Target**: Alphabet (2024)
- **Dense vs BM25 Top-5 Overlap**: 2 chunks (Jaccard: 0.25)
- **Reranker Shift**: Incorrect promotion (less relevant chunk promoted)

| Mode | Rank | Chunk ID | Company | FY | Grade | Preview |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| Dense | 1 | `alphabet_2024_p57_c144` | Alphabet | 2023 | **0/3** | (21,435)  (54,068)  (11,550)  Proceeds from sale of interest in consolidated entities, net... |
| BM25 | 1 | `alphabet_2025_p50_c133` | Alphabet | 2024 | **1/3** | ITEM 8. FINANCIAL STATEMENTS AND SUPPLEMENTARY DATA Alphabet Inc. INDEX TO CONSOLIDATED FI... |
| Hybrid | 1 | `alphabet_2025_p50_c133` | Alphabet | 2024 | **1/3** | ITEM 8. FINANCIAL STATEMENTS AND SUPPLEMENTARY DATA Alphabet Inc. INDEX TO CONSOLIDATED FI... |
| Rerank | 1 | `jpmorgan_2026_p61_c162` | jpMorgan | 2025 | **0/3** | Consolidated cash flows analysis  The following is a discussion of cash flow activities du... |

### Q22: "Item 1A Risk Factors supply chain disruptions and critical mineral availability for Tesla"
- **Category**: Risk Factors / Supply Chain | **Target**: Tesla (2024)
- **Dense vs BM25 Top-5 Overlap**: 0 chunks (Jaccard: 0.0)
- **Reranker Shift**: No shift (identical Top-1)

| Mode | Rank | Chunk ID | Company | FY | Grade | Preview |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| Dense | 1 | `tesla_2024_p23_c041` | Tesla | 2024 | **1/3** | into this Annual Report on Form 10-K.  ITEM 1A. RISK FACTORS  You should carefully conside... |
| BM25 | 1 | `walmart_2023_p37_c108` | Walmart | 2023 | **0/3** | presence. We compete with a number of companies for attracting and retaining quality assoc... |
| Hybrid | 1 | `tesla_2024_p23_c041` | Tesla | 2024 | **1/3** | into this Annual Report on Form 10-K.  ITEM 1A. RISK FACTORS  You should carefully conside... |
| Rerank | 1 | `tesla_2024_p23_c041` | Tesla | 2024 | **1/3** | into this Annual Report on Form 10-K.  ITEM 1A. RISK FACTORS  You should carefully conside... |


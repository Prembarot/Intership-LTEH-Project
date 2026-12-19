"""Phase 4-6 service: Universal 4-level skill taxonomy, matching, scoring, and ranking.

Supports four controlled matching levels across all L&T departments:
  Level 1: Exact Match
  Level 2: Context-Safe Alias / Equivalent Match
  Level 3: Parent Skill / Subskill / Tool / Methodology / Certification Relationship Match
  Level 4: Universal Contextual / Semantic Evidence Match (department-independent)

Numeric scores are always computed deterministically in Python with anti-double-counting
and requirement-level evidence weighting.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from difflib import SequenceMatcher
from functools import lru_cache
import hashlib
import math
import os
import re
import time
from typing import Any, Iterable
import unicodedata

from schemas.jd_schema import JobDescription
from schemas.matching_schema import (
    CategoryInterpretationSpec,
    ComponentScoreBreakdown,
    ConfidenceIndicators,
    DynamicCategoryScore,
    DynamicScoringCategory,
    EvidenceClassification,
    ExperienceEvaluationDetails,
    GeminiCategoryInterpretationList,
    GeminiCustomCategoryEvalBatch,
    JDInterpretedRequirements,
    ScoringWeights,
    SkillMatchItem,
    SkillMatchingDetails,
    SkillScoringConfig,
    TaxonomyRelationType,
    TaxonomyRelationshipSuggestion,
)
from schemas.report_schema import AIRecommendation, CandidateSummaryItem
from schemas.resume_schema import ExtractedResume
from services.resume_processing.queue_service import (
    BatchSessionRecord,
    CandidateSessionRecord,
)

# Strictly mutually distinct technology pairs that must NEVER cross-match.
_DISTINCT_CONFLICT_PAIRS: tuple[tuple[str, str], ...] = (
    ("java", "javascript"),
    ("c", "c++"),
    ("c", "c#"),
    ("c++", "c#"),
    ("sql", "nosql"),
    ("tensorflow", "pytorch"),
    ("react", "react native"),
    ("angular", "angularjs"),
)

# Closely related but non-equivalent frameworks/tools surfaced strictly as partial matches
# when the required JD skill is absent (never credited as equivalent full matches).
_RELATED_FRAMEWORK_FAMILIES: dict[str, tuple[tuple[str, ...], str]] = {
    "tensorflow": (("pytorch", "keras", "jax"), "deep learning framework"),
    "pytorch": (("tensorflow", "keras", "jax"), "deep learning framework"),
    "keras": (("tensorflow", "pytorch"), "deep learning API"),
    "amazon web services": (("azure", "google cloud platform"), "cloud platform"),
    "azure": (("amazon web services", "google cloud platform"), "cloud platform"),
    "google cloud platform": (("amazon web services", "azure"), "cloud platform"),
    "power bi": (("tableau", "looker", "qlikview"), "BI visualization tool"),
    "tableau": (("power bi", "looker", "qlikview"), "BI visualization tool"),
    "fastapi": (("flask", "django"), "Python web framework"),
    "django": (("fastapi", "flask"), "Python web framework"),
    "flask": (("fastapi", "django"), "Python web framework"),
    "react": (("angular", "vuejs"), "frontend framework"),
    "angular": (("react", "vuejs"), "frontend framework"),
    "staad.pro": (("etabs", "sap2000"), "structural analysis software"),
    "etabs": (("staad.pro", "sap2000"), "structural analysis software"),
    "sap ariba": (("oracle scm", "coupa"), "procurement platform"),
}

# Unconditional controlled aliases (equivalent terms across domains).
_SKILL_ALIASES: dict[str, str] = {
    "py": "python",
    "python3": "python",
    "ecmascript": "javascript",
    "ts": "typescript",
    "sklearn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "scikit-learn": "scikit-learn",
    "tf": "tensorflow",
    "ml": "machine learning",
    "dl": "deep learning",
    "ai": "artificial intelligence",
    "nlp": "natural language processing",
    "llm": "large language models",
    "llms": "large language models",
    "large language model": "large language models",
    "large language models": "large language models",
    "genai": "generative ai",
    "gen ai": "generative ai",
    "deeplearning": "deep learning",
    "datascience": "data science",
    "dataanalytics": "data analysis",
    "data analytics": "data analysis",
    "dbms": "database management",
    "rag": "retrieval augmented generation",
    "retrieval-augmented generation": "retrieval augmented generation",
    "sql server": "microsoft sql server",
    "mssql": "microsoft sql server",
    "ms sql server": "microsoft sql server",
    "ms sql": "microsoft sql server",
    "microsoft sql server": "microsoft sql server",
    "postgres": "postgresql",
    "postgresql": "postgresql",
    "rest api": "restful api",
    "rest apis": "restful api",
    "restful apis": "restful api",
    "restful api": "restful api",
    "fastapi": "fastapi",
    "fast api": "fastapi",
    "node": "nodejs",
    "node.js": "nodejs",
    "react.js": "react",
    "reactjs": "react",
    "next.js": "nextjs",
    "vue.js": "vuejs",
    "ci/cd": "cicd",
    "ci cd": "cicd",
    "k8s": "kubernetes",
    "powerbi": "power bi",
    "power bi": "power bi",
    "microsoft power bi": "power bi",
    "autodesk autocad": "autocad",
    "autocad": "autocad",
    "staad pro": "staad.pro",
    "staad.pro": "staad.pro",
    "geometric dimensioning and tolerancing": "gd&t",
    "gd&t": "gd&t",
    "3d modeling": "3d modelling",
    "3d modelling": "3d modelling",
    "financial modelling": "financial modeling",
    "financial modeling": "financial modeling",
    "fp&a": "financial planning and analysis",
    "boq": "bill of quantities",
    "bill of quantities": "bill of quantities",
    "hse": "health safety and environment",
    "ehs": "health safety and environment",
    "health safety and environment": "health safety and environment",
    "qa": "quality assurance",
    "qc": "quality control",
    "ats": "applicant tracking systems",
    "applicant tracking system": "applicant tracking systems",
    "applicant tracking systems": "applicant tracking systems",
    "plc": "programmable logic controller",
    "programmable logic controllers": "programmable logic controller",
    "dcs": "distributed control system",
    "scada": "supervisory control and data acquisition",
    "primavera p6": "oracle primavera",
    "oracle primavera": "oracle primavera",
    "oop": "object-oriented programming",
    "object oriented programming": "object-oriented programming",
    "dsa": "data structures and algorithms",
    "aws": "amazon web services",
    "amazon web services": "amazon web services",
    "gcp": "google cloud platform",
    "google cloud": "google cloud platform",
    "microsoft azure": "azure",
    "opencv": "opencv",
    "spacy": "spacy",
    "pytorch": "pytorch",
    "torch": "pytorch",
    "huggingface": "hugging face",
    "hugging face": "hugging face",
    "mlops": "mlops",
    "ml ops": "mlops",
    "ms excel": "excel",
    "microsoft excel": "excel",
    "sci-kit learn": "scikit-learn",
    "eda": "exploratory data analysis",
    "k8": "kubernetes",
    "git hub": "github",
    "oop programming": "object-oriented programming",
}

# Ambiguous short abbreviations that ONLY resolve when domain context confirms meaning.
_CONTEXT_GATED_ALIASES: dict[str, tuple[str, tuple[str, ...], tuple[str, ...]]] = {
    "js": (
        "javascript",
        (
            "javascript",
            "frontend",
            "web",
            "react",
            "node",
            "nodejs",
            "typescript",
            "html",
            "css",
            "angular",
            "vue",
            "software",
            "full stack",
            "developer",
            "programming",
        ),
        ("job safety",),
    ),
    "cv": (
        "computer vision",
        (
            "computer vision",
            "opencv",
            "image processing",
            "object detection",
            "yolo",
            "cnn",
            "machine learning",
            "deep learning",
            "segmentation",
        ),
        ("control valve", "curriculum vitae"),
    ),
    "p6": (
        "oracle primavera",
        ("primavera", "project", "scheduling", "planning", "gantt", "epc"),
        (),
    ),
}

# Descriptive noun/phrase suffixes safely stripped ONLY when multi-word descriptor trails a base tech.
_TRAILING_QUALIFIER_WORDS = (
    "programming",
    "language",
    "languages",
    "projects",
    "project",
    "queries",
    "query",
    "querying",
    "development",
    "engineering",
    "database",
    "databases",
    "frameworks",
    "framework",
    "library",
    "libraries",
    "tools",
    "basics",
    "fundamentals",
    "skills",
    "concepts",
)

_STOPWORDS = {
    "and",
    "the",
    "with",
    "for",
    "from",
    "into",
    "using",
    "within",
    "across",
    "build",
    "work",
    "role",
    "experience",
    "years",
    "degree",
    "related",
    "discipline",
    "field",
    "equivalent",
    "qualification",
    "or",
    "in",
    "of",
    "to",
    "a",
    "an",
    "on",
    "by",
    "as",
}


@dataclass(frozen=True)
class SkillTaxonomyNode:
    """Extensible relationship definition for a canonical parent skill or competency."""

    parent: str
    subskills: tuple[str, ...] = ()
    tools: tuple[str, ...] = ()
    methodologies: tuple[str, ...] = ()
    certifications: tuple[str, ...] = ()
    related_skills: tuple[str, ...] = ()
    contextual_cues: tuple[str, ...] = ()
    conflict_exclusions: tuple[str, ...] = ()


def _build_default_taxonomy() -> dict[str, SkillTaxonomyNode]:
    """Construct multi-department extensible taxonomy covering engineering, IT, and corporate roles."""
    nodes = [
        SkillTaxonomyNode(
            parent="machine learning",
            subskills=(
                "supervised learning",
                "unsupervised learning",
                "regression",
                "classification",
                "clustering",
                "hierarchical clustering",
                "decision trees",
                "random forest",
                "ensemble learning",
                "xgboost",
                "gradient boosting",
                "lightgbm",
                "logistic regression",
                "linear regression",
                "naive bayes",
                "support vector machines",
                "svm",
                "knn",
                "k-nearest neighbors",
                "k-means clustering",
                "k-means",
                "pca",
                "feature engineering",
                "model training",
                "model evaluation",
                "hyperparameter tuning",
                "model deployment",
            ),
            tools=("scikit-learn", "mlflow"),
            methodologies=("cross validation", "cross-validation", "crisp-dm"),
            related_skills=("statistics", "data science", "data preprocessing"),
            contextual_cues=(
                "predictive modeling",
                "predictive model",
                "classification model",
                "regression model",
                "predictive analytics",
                "trained predictive models",
            ),
        ),
        SkillTaxonomyNode(
            parent="deep learning",
            subskills=(
                "convolutional neural networks",
                "cnn",
                "recurrent neural networks",
                "rnn",
                "lstm",
                "gru",
                "autoencoder",
                "transformers",
                "transformer architecture",
                "backpropagation",
                "computer vision",
                "transfer learning",
            ),
            tools=("tensorflow", "pytorch", "keras"),
            related_skills=("machine learning", "artificial intelligence"),
            contextual_cues=(
                "neural network",
                "neural networks",
                "deep neural network",
                "deep neural networks",
                "cnn",
                "transformer model",
                "object detection",
                "image segmentation",
            ),
        ),
        SkillTaxonomyNode(
            parent="natural language processing",
            subskills=(
                "text classification",
                "named entity recognition",
                "ner",
                "sentiment analysis",
                "tokenization",
                "lemmatization",
                "text mining",
                "topic modeling",
                "information extraction",
            ),
            tools=("spacy", "nltk", "hugging face"),
            contextual_cues=("language model", "text corpus", "document parsing"),
        ),
        SkillTaxonomyNode(
            parent="large language models",
            subskills=(
                "prompt engineering",
                "retrieval augmented generation",
                "fine-tuning llm",
                "instruction tuning",
                "embeddings",
                "vector search",
            ),
            tools=("langchain", "llamaindex", "gpt", "gemini", "claude", "llama"),
            related_skills=("generative ai", "natural language processing"),
            contextual_cues=("llm pipeline", "rag pipeline", "agentic workflow"),
        ),
        SkillTaxonomyNode(
            parent="sql",
            subskills=(
                "sql queries",
                "joins",
                "joins and subqueries",
                "subqueries",
                "stored procedures",
                "query optimization",
                "database schema design",
                "relational database",
                "relational databases",
            ),
            tools=(
                "postgresql",
                "mysql",
                "sqlite",
                "microsoft sql server",
                "oracle sql",
                "t-sql",
                "pl/sql",
            ),
            conflict_exclusions=("nosql", "non-relational", "mongodb", "cassandra", "dynamodb"),
        ),
        SkillTaxonomyNode(
            parent="microsoft sql server",
            subskills=("t-sql", "tsql", "stored procedures"),
            tools=("ssms", "sql server management studio"),
        ),
        SkillTaxonomyNode(
            parent="restful api",
            subskills=(
                "api design",
                "rest endpoint",
                "rest endpoints",
                "http endpoints",
                "api endpoints",
                "json api",
            ),
            tools=("fastapi", "django rest framework", "flask", "swagger", "openapi", "postman"),
        ),
        SkillTaxonomyNode(
            parent="cicd",
            subskills=("deployment pipeline", "automated deployment", "build automation"),
            tools=("github actions", "jenkins", "gitlab ci", "azure devops"),
            methodologies=("continuous integration", "continuous deployment", "gitops"),
        ),
        SkillTaxonomyNode(
            parent="devops",
            subskills=("containerization", "orchestration", "infrastructure as code", "cicd"),
            tools=("docker", "kubernetes", "terraform", "ansible", "jenkins", "github actions"),
            methodologies=("continuous integration", "continuous deployment", "site reliability"),
        ),
        SkillTaxonomyNode(
            parent="mechanical design",
            subskills=(
                "cad",
                "3d modelling",
                "gd&t",
                "2d drafting",
                "sheet metal design",
                "tolerance stackup",
                "finite element analysis",
                "fea",
                "piping layout",
                "pressure vessel design",
                "dfm",
            ),
            tools=("solidworks", "catia", "autocad", "creo", "nx", "ansys", "inventor", "e3d", "pdms"),
            methodologies=("asme", "fmea", "design review", "iso standards"),
            contextual_cues=("designed mechanical assemblies", "3d cad models", "engineering drawings", "geometric tolerances"),
        ),
        SkillTaxonomyNode(
            parent="power systems",
            subskills=(
                "transformers",
                "switchgear",
                "load flow analysis",
                "protection systems",
                "short circuit analysis",
                "relay coordination",
                "substation design",
                "earthing",
                "power distribution",
                "cable sizing",
                "motor control centers",
            ),
            tools=("etap", "digsilent", "pscad", "autocad electrical"),
            methodologies=("iec standards", "ieee standards", "arc flash study"),
            contextual_cues=("mv/lv distribution", "high voltage", "protection relay", "power grid"),
        ),
        SkillTaxonomyNode(
            parent="structural engineering",
            subskills=(
                "reinforced concrete design",
                "rcc design",
                "steel structures",
                "structural analysis",
                "foundation design",
                "seismic analysis",
                "wind load analysis",
                "bar bending schedule",
            ),
            tools=("staad.pro", "etabs", "sap2000", "safe", "tekla", "revit"),
            methodologies=("is 456", "is 800", "aci 318", "eurocode"),
            contextual_cues=("structural drawings", "structural calculations", "steel and concrete structures"),
        ),
        SkillTaxonomyNode(
            parent="instrumentation and control",
            subskills=(
                "control systems",
                "loop diagrams",
                "instrument sizing",
                "control valve sizing",
                "calibration",
                "hazardous area classification",
                "piping and instrumentation diagram",
                "cause and effect matrix",
            ),
            tools=("programmable logic controller", "supervisory control and data acquisition", "distributed control system", "intools", "spi", "hmi"),
            methodologies=("isa standards", "sil", "functional safety", "iec 61511"),
            contextual_cues=("field instrumentation", "control loops", "pressure transmitters"),
        ),
        SkillTaxonomyNode(
            parent="chemical engineering",
            subskills=(
                "process simulation",
                "mass and energy balance",
                "heat exchanger design",
                "distillation",
                "equipment sizing",
                "line sizing",
                "piping and instrumentation diagram",
                "process flow diagram",
            ),
            tools=("aspen plus", "aspen hysys", "hysys", "htri", "flarenet"),
            methodologies=("hazop", "pha", "process safety"),
            contextual_cues=("process flow diagrams", "material balance", "heat and mass balance"),
        ),
        SkillTaxonomyNode(
            parent="talent acquisition",
            subskills=(
                "candidate sourcing",
                "resume screening",
                "interview coordination",
                "offer negotiation",
                "onboarding",
                "boolean search",
                "talent pipeline",
                "stakeholder management",
            ),
            tools=("applicant tracking systems", "linkedin recruiter", "workday", "greenhouse", "naukri", "sap successfactors"),
            methodologies=("structured interviewing", "end-to-end recruitment", "competency-based interviewing"),
            certifications=("shrm-cp", "shrm-scp", "phr", "sphr"),
            contextual_cues=("sourced candidates", "screened resumes", "coordinated interviews", "hiring managers"),
        ),
        SkillTaxonomyNode(
            parent="financial analysis",
            subskills=(
                "budgeting",
                "forecasting",
                "variance analysis",
                "financial modeling",
                "financial reporting",
                "ratio analysis",
                "cash flow analysis",
                "cost accounting",
                "valuation",
            ),
            tools=("excel", "power bi", "sap fico", "tally", "oracle financials", "tableau"),
            methodologies=("ifrs", "gaap", "dcf", "npv", "irr"),
            certifications=("cfa", "cpa", "chartered accountant", "acca", "frm"),
            contextual_cues=("budget vs actual", "financial statements", "p&l analysis"),
        ),
        SkillTaxonomyNode(
            parent="procurement and supply chain",
            subskills=(
                "vendor management",
                "vendor evaluation",
                "rfq",
                "rfp",
                "commercial bid evaluation",
                "purchase orders",
                "supplier negotiation",
                "vendor negotiation",
                "inventory management",
                "expediting",
                "logistics",
                "contract administration",
            ),
            tools=("sap mm", "sap ariba", "oracle scm", "coupa"),
            methodologies=("three-way matching", "incoterms", "total cost of ownership", "just-in-time"),
            certifications=("cscp", "cpsm", "cips"),
            contextual_cues=("negotiated with suppliers", "floated rfqs", "procurement cycle", "commercial evaluation"),
        ),
        SkillTaxonomyNode(
            parent="quality assurance",
            subskills=(
                "quality inspection",
                "non-conformance management",
                "ncr",
                "capa",
                "internal audit",
                "test planning",
                "defect tracking",
                "welding inspection",
                "ndt",
            ),
            tools=("selenium", "jira", "minitab"),
            methodologies=("iso 9001", "six sigma", "lean manufacturing", "tqm", "spc", "pdca", "root cause analysis"),
            certifications=("cqa", "six sigma green belt", "six sigma black belt", "asnt ndt", "cswip"),
            contextual_cues=("quality audits", "corrective and preventive actions", "zero defect"),
        ),
        SkillTaxonomyNode(
            parent="health safety and environment",
            subskills=(
                "risk assessment",
                "hazard identification",
                "incident investigation",
                "safety audit",
                "permit to work",
                "ptw",
                "emergency response planning",
                "environmental compliance",
            ),
            methodologies=("hazop", "jsa", "job safety analysis", "hira", "loto", "lockout tagout", "iso 45001", "iso 14001"),
            certifications=("nebosh", "iosh", "osha"),
            contextual_cues=("identified operational hazards", "evaluated their impact", "mitigation plans", "safety compliance"),
        ),
        SkillTaxonomyNode(
            parent="risk assessment",
            subskills=("hazard identification", "risk analysis", "risk mitigation", "impact assessment"),
            methodologies=("hira", "hazop", "jsa", "job safety analysis", "fmea"),
            contextual_cues=("identified operational hazards", "evaluated their impact", "implemented mitigation plans", "risk mitigation plan"),
        ),
        SkillTaxonomyNode(
            parent="project management",
            subskills=(
                "project planning",
                "scheduling",
                "budget tracking",
                "milestone tracking",
                "resource allocation",
                "risk management",
                "stakeholder communication",
                "project controls",
            ),
            tools=("oracle primavera", "ms project", "microsoft project", "jira", "smartsheet"),
            methodologies=("agile", "scrum", "kanban", "waterfall", "earned value management", "evm", "critical path method", "wbs"),
            certifications=("pmp", "prince2", "csm", "capm"),
            contextual_cues=("managed project timelines", "coordinated deliverables", "cross-functional stakeholders"),
        ),
        SkillTaxonomyNode(
            parent="operations and maintenance",
            subskills=(
                "preventive maintenance",
                "corrective maintenance",
                "predictive maintenance",
                "condition monitoring",
                "vibration analysis",
                "root cause failure analysis",
                "rcfa",
                "turnaround management",
                "shutdown maintenance",
            ),
            tools=("sap pm", "maximo", "cmms"),
            methodologies=("tpm", "total productive maintenance", "rcm", "reliability centered maintenance", "fmea"),
            contextual_cues=("equipment maintenance", "plant reliability", "downtime reduction", "rotating equipment"),
        ),
        SkillTaxonomyNode(
            parent="predictive maintenance",
            subskills=("condition monitoring", "vibration analysis", "anomaly detection", "failure prediction", "remaining useful life"),
            methodologies=("rcm", "reliability centered maintenance", "fmea"),
            contextual_cues=(
                "predictive model using historical equipment sensor data",
                "identify possible machine failures",
                "equipment sensor data",
                "machine failures",
                "predictive maintenance",
            ),
        ),
        SkillTaxonomyNode(
            parent="business development",
            subskills=(
                "lead generation",
                "client acquisition",
                "proposal preparation",
                "tender management",
                "bid management",
                "account management",
                "client relationship",
            ),
            tools=("salesforce", "hubspot", "crm"),
            contextual_cues=("commercial proposals", "client acquisition", "business pipeline", "b2b sales"),
        ),
        SkillTaxonomyNode(
            parent="team leadership",
            subskills=(
                "team management",
                "people management",
                "mentoring",
                "delegation",
                "performance management",
                "cross-functional coordination",
            ),
            contextual_cues=(
                "managed a team of",
                "led a team of",
                "supervised engineers",
                "coordinated project deliverables",
                "mentored engineers",
            ),
        ),
        SkillTaxonomyNode(
            parent="data science and analytics",
            subskills=(
                "exploratory data analysis",
                "statistical analysis",
                "hypothesis testing",
                "a/b testing",
                "data visualization",
                "data wrangling",
                "data preprocessing",
                "predictive analytics",
                "etl",
            ),
            tools=("pandas", "numpy", "scipy", "matplotlib", "seaborn", "power bi", "tableau", "sql", "excel"),
            methodologies=("crisp-dm", "regression analysis", "time series forecasting"),
            contextual_cues=("analyzed large datasets", "built dashboards", "statistical insights", "data pipeline"),
        ),
        SkillTaxonomyNode(
            parent="data analysis",
            subskills=(
                "exploratory data analysis",
                "data visualization",
                "statistical analysis",
                "data cleaning",
                "data wrangling",
                "reporting",
            ),
            tools=("pandas", "numpy", "matplotlib", "seaborn", "sql", "excel", "power bi", "tableau"),
            related_skills=("data science and analytics", "statistics"),
            contextual_cues=("analyzed datasets", "built dashboards", "extracted insights"),
        ),
        SkillTaxonomyNode(
            parent="generative ai",
            subskills=(
                "large language models",
                "retrieval augmented generation",
                "prompt engineering",
                "fine-tuning llm",
                "text generation",
                "agentic workflow",
                "embeddings",
            ),
            tools=("langchain", "llamaindex", "gpt", "gemini", "claude", "hugging face"),
            related_skills=("natural language processing", "deep learning"),
            contextual_cues=("llm pipeline", "rag pipeline", "generative models"),
        ),
        SkillTaxonomyNode(
            parent="computer vision",
            subskills=(
                "image classification",
                "object detection",
                "image segmentation",
                "image processing",
                "optical character recognition",
                "cnn",
            ),
            tools=("opencv", "yolo", "pytorch", "tensorflow", "keras"),
            related_skills=("deep learning", "machine learning"),
            contextual_cues=("image dataset", "bounding boxes", "video analytics"),
        ),
        SkillTaxonomyNode(
            parent="database management",
            subskills=(
                "sql",
                "database schema design",
                "relational databases",
                "query optimization",
                "indexing",
                "data modeling",
            ),
            tools=("mysql", "postgresql", "sqlite", "microsoft sql server", "oracle sql", "mongodb"),
            contextual_cues=("managed relational databases", "designed database schemas"),
        ),
        SkillTaxonomyNode(
            parent="software development",
            subskills=(
                "backend development",
                "frontend development",
                "full stack development",
                "object-oriented programming",
                "data structures and algorithms",
                "design patterns",
                "microservices",
                "unit testing",
                "version control",
                "restful api",
                "system design",
            ),
            tools=("git", "docker", "kubernetes", "postman", "pytest"),
            methodologies=("agile", "scrum", "tdd", "code review", "cicd"),
            contextual_cues=("designed scalable apis", "production microservices", "software architecture"),
        ),
        SkillTaxonomyNode(
            parent="cybersecurity",
            subskills=(
                "network security",
                "application security",
                "vulnerability assessment",
                "penetration testing",
                "siem",
                "incident response",
                "identity and access management",
                "iam",
                "threat modeling",
                "security operations",
            ),
            tools=("splunk", "wireshark", "nessus", "burp suite", "metasploit"),
            methodologies=("owasp", "iso 27001", "nist", "zero trust", "soc 2"),
            certifications=("cissp", "ceh", "cism", "comptia security+"),
            contextual_cues=("security audits", "mitigated vulnerabilities", "threat detection", "access controls"),
        ),
        SkillTaxonomyNode(
            parent="sales and marketing",
            subskills=(
                "b2b sales",
                "digital marketing",
                "seo",
                "sem",
                "lead generation",
                "account management",
                "campaign management",
                "market research",
                "content marketing",
                "revenue growth",
            ),
            tools=("salesforce", "hubspot", "google analytics", "crm"),
            methodologies=("funnel optimization", "inbound marketing", "account-based marketing"),
            contextual_cues=("generated qualified leads", "closed enterprise deals", "marketing campaigns"),
        ),
    ]
    return {node.parent: node for node in nodes}


SKILL_TAXONOMY: dict[str, SkillTaxonomyNode] = _build_default_taxonomy()


def register_taxonomy_skill(node: SkillTaxonomyNode) -> None:
    """Dynamically register or extend a taxonomy relationship node at runtime."""
    SKILL_TAXONOMY[node.parent.strip().lower()] = node


@dataclass(frozen=True)
class _CandidateEvidenceRecord:
    original_skill: str
    norm_skill: str
    evidence: str
    section: str
    is_demonstrated: bool
    is_certification: bool
    classification: EvidenceClassification
    token_key: str


# Dotted technical identifiers that MUST preserve their dots during normalization.
_PROTECTED_DOT_TERMS: frozenset[str] = frozenset(
    {
        ".net",
        "asp.net",
        "vb.net",
        "node.js",
        "next.js",
        "vue.js",
        "react.js",
        "d3.js",
        "three.js",
        "staad.pro",
    }
)


@lru_cache(maxsize=4096)
def normalize_text_surface(text: str) -> str:
    """Normalize Unicode forms, dashes, invisible characters, and whitespace safely."""
    if not text:
        return ""
    # NFKC converts compatibility chars, full-width text, ligatures, and NBSP consistently.
    normalized = unicodedata.normalize("NFKC", text)
    # Remove zero-width / BOM invisible characters.
    normalized = re.sub(r"[\u200b-\u200d\u2060\ufeff]", "", normalized)
    # Normalize Unicode hyphens/dashes to ASCII hyphen.
    normalized = re.sub(r"[\u2010-\u2015\u2212]", "-", normalized)
    # Replace all whitespace sequences (tabs, newlines, multiple spaces) with a single space.
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


@lru_cache(maxsize=4096)
def _normalize_spaced_key(skill: str) -> str:
    """Normalize case, spacing, and non-protected separator punctuation without losing technical symbols."""
    cleaned = normalize_text_surface(skill).lower()
    if not cleaned:
        return ""
    if cleaned in _PROTECTED_DOT_TERMS:
        return cleaned

    # Preserve protected suffixes/prefixes like .net, .js, .pro while replacing internal separators
    # (hyphens, underscores, dots in phrases like Machine.Learning) cleanly with spaces.
    def _replace_dot(match: re.Match[str]) -> str:
        full_slice = cleaned[max(0, match.start() - 10) : match.end() + 6]
        if any(term in full_slice for term in _PROTECTED_DOT_TERMS) or re.match(
            r"^\.(?:net|js|pro)\b", cleaned[match.start() :]
        ):
            return "."
        return " "

    cleaned = re.sub(r"(?<=\w)[-_]+(?=\w)", " ", cleaned)
    cleaned = re.sub(r"(?<=\w)\.(?=\w)", _replace_dot, cleaned)
    cleaned = re.sub(r"[^\w\s+#.&/-]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


@lru_cache(maxsize=4096)
def _compact_skill_key(skill: str) -> str:
    """Build space/separator-collapsed key for MachineLearning vs Machine Learning while preserving +, #, &."""
    spaced = _normalize_spaced_key(skill)
    if not spaced:
        return ""
    if spaced.startswith("."):
        return "." + re.sub(r"[\s._/-]+", "", spaced[1:])
    return re.sub(r"[\s._/-]+", "", spaced)


@lru_cache(maxsize=4096)
def _strip_version_tokens(text: str) -> str:
    """Remove trailing version suffixes like '2.x', '3.10', 'v2' while keeping C++/C# intact."""
    return re.sub(
        r"(?:\s+v?\d+(?:\.(?:\d+|x))+|\s+v\d+|\s+\d+(?:\.\d+|x))$",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()


@lru_cache(maxsize=1)
def _known_compact_skill_lookup() -> dict[str, str]:
    """Map compact keys (>=5 chars) of known canonical skills back to canonical spaced names."""
    lookup: dict[str, str] = {}
    for canonical in list(_SKILL_ALIASES.values()) + list(SKILL_TAXONOMY.keys()):
        ck = _compact_skill_key(canonical)
        if len(ck) >= 5 and ck not in lookup:
            lookup[ck] = canonical
    return lookup


@lru_cache(maxsize=4096)
def _normalize_skill_token_cached(skill: str, context_text_lower: str = "") -> str:
    """Normalize skill names safely across Unicode, case, spacing, versions, and controlled aliases."""
    spaced = _normalize_spaced_key(skill)
    if not spaced:
        return ""
    cleaned = _strip_version_tokens(spaced)

    if cleaned in _CONTEXT_GATED_ALIASES and context_text_lower:
        target, positives, exclusions = _CONTEXT_GATED_ALIASES[cleaned]
        if any(_phrase_in_text_boundary(pos, context_text_lower) for pos in positives) and not any(
            _phrase_in_text_boundary(exc, context_text_lower) for exc in exclusions
        ):
            return target

    # Preserve hyphenated canonical aliases such as 'scikit-learn', 't-sql', 'ci/cd'.
    raw_dash_lower = _strip_version_tokens(normalize_text_surface(skill).lower())
    if raw_dash_lower in _SKILL_ALIASES:
        return _SKILL_ALIASES[raw_dash_lower]
    if cleaned in _SKILL_ALIASES:
        return _SKILL_ALIASES[cleaned]
    if cleaned in SKILL_TAXONOMY:
        return cleaned

    compact_cleaned = _compact_skill_key(cleaned)
    compact_lookup = _known_compact_skill_lookup()
    if compact_cleaned in compact_lookup:
        return compact_lookup[compact_cleaned]

    # Check CamelCase-joined / suffix-joined variants like 'PythonProgramming' -> 'python'
    if " " not in cleaned and len(cleaned) >= 8:
        for qual in _TRAILING_QUALIFIER_WORDS:
            if cleaned.endswith(qual) and len(cleaned) - len(qual) >= 2:
                stem_cand = cleaned[: -len(qual)].strip()
                if stem_cand in _SKILL_ALIASES:
                    return _SKILL_ALIASES[stem_cand]
                if stem_cand in SKILL_TAXONOMY or stem_cand in {
                    "python", "java", "sql", "javascript", "typescript", "docker", "kubernetes"
                }:
                    return stem_cand

    # Strip non-essential descriptive trailing noun words (e.g., 'Python Programming' -> 'python').
    words = cleaned.split()
    while len(words) >= 2 and words[-1] in _TRAILING_QUALIFIER_WORDS:
        candidate = " ".join(words[:-1]).strip()
        if not candidate:
            break
        words = candidate.split()
        cleaned = candidate
        if cleaned in _SKILL_ALIASES:
            return _SKILL_ALIASES[cleaned]
        if cleaned in SKILL_TAXONOMY:
            return cleaned

    cleaned = _strip_version_tokens(cleaned)
    return _SKILL_ALIASES.get(cleaned, cleaned)


def normalize_skill_token(skill: str, context_text_lower: str = "") -> str:
    """Public normalization API delegating to cached Unicode/spacing/alias normalizer."""
    return _normalize_skill_token_cached(skill or "", context_text_lower or "")


def _is_forbidden_conflict(norm_a: str, norm_b: str) -> bool:
    """Prevent explicitly distinct technologies from ever matching each other."""
    for x, y in _DISTINCT_CONFLICT_PAIRS:
        if (norm_a == x and norm_b == y) or (norm_a == y and norm_b == x):
            return True
    return False


def deduplicate_skills(skills: Iterable[str]) -> list[str]:
    """Deduplicate skill names by normalized and compact keys while preserving first casing."""
    unique: list[str] = []
    seen_norm: set[str] = set()
    seen_compact: set[str] = set()
    for skill in skills:
        raw = normalize_text_surface(str(skill))
        if not raw:
            continue
        norm = normalize_skill_token(raw)
        comp = _compact_skill_key(raw)
        if norm and norm not in seen_norm and (len(comp) < 4 or comp not in seen_compact):
            unique.append(raw)
            seen_norm.add(norm)
            if len(comp) >= 4:
                seen_compact.add(comp)
    return unique


def _phrase_in_text_boundary(phrase: str, text_lower: str) -> bool:
    """Check whether phrase appears in text on clean non-alphanumeric boundaries."""
    escaped = re.escape(phrase)
    return bool(re.search(rf"(?<![a-z0-9+#]){escaped}(?![a-z0-9+#])", text_lower))


def _build_context_text(
    approved_jd: JobDescription, extracted_resume: ExtractedResume
) -> str:
    """Assemble lowercase resume & role context for context-gated alias resolution."""
    parts = [
        approved_jd.job_title,
        " ".join(extracted_resume.technical_skills),
        " ".join(extracted_resume.soft_skills),
        " ".join(extracted_resume.certifications),
    ]
    for w in extracted_resume.work_experience:
        parts.append(f"{w.job_title or ''} {' '.join(w.responsibilities)}")
    for p in extracted_resume.projects:
        parts.append(f"{p.project_name or ''} {p.description or ''} {' '.join(p.technologies_used)}")
    return " ".join(parts).lower()


def _gather_candidate_evidence(
    extracted_resume: ExtractedResume,
    context_text_lower: str = "",
) -> tuple[list[_CandidateEvidenceRecord], list[tuple[str, str, bool]]]:
    """Collect structured multi-section skill evidence and searchable text snippets."""
    records: list[_CandidateEvidenceRecord] = []
    seen_keys: set[tuple[str, str, str]] = set()

    def _add_record(
        orig: str,
        evidence: str,
        section: str,
        is_demonstrated: bool,
        is_certification: bool,
        explicit_norm: str = "",
    ) -> None:
        clean_orig = orig.strip()
        if not clean_orig:
            return
        norm = normalize_skill_token(clean_orig, context_text_lower)
        if is_certification:
            classification: EvidenceClassification = "B_demonstrated" if is_demonstrated else "A_listed"
        elif is_demonstrated:
            classification = "B_demonstrated"
        else:
            classification = "A_listed"

        key = (clean_orig.lower(), norm, section.lower())
        if key not in seen_keys:
            records.append(
                _CandidateEvidenceRecord(
                    original_skill=clean_orig,
                    norm_skill=norm,
                    evidence=evidence.strip() or clean_orig,
                    section=section,
                    is_demonstrated=is_demonstrated,
                    is_certification=is_certification,
                    classification=classification,
                    token_key=norm or clean_orig.lower(),
                )
            )
            seen_keys.add(key)

        if explicit_norm:
            norm_exp = normalize_skill_token(explicit_norm, context_text_lower)
            if (
                norm_exp
                and not _is_forbidden_conflict(norm, norm_exp)
                and (explicit_norm.lower(), norm_exp, section.lower()) not in seen_keys
            ):
                records.append(
                    _CandidateEvidenceRecord(
                        original_skill=clean_orig,
                        norm_skill=norm_exp,
                        evidence=evidence.strip() or clean_orig,
                        section=section,
                        is_demonstrated=is_demonstrated,
                        is_certification=is_certification,
                        classification=classification,
                        token_key=norm_exp,
                    )
                )
                seen_keys.add((explicit_norm.lower(), norm_exp, section.lower()))

    # 1. Rich skill_evidence extracted across all sections
    for item in extracted_resume.skill_evidence:
        ev_type = (item.evidence_type or "Explicit").lower()
        sec_low = (item.section or "").lower()
        is_cert = ev_type == "certification" or "certif" in sec_low
        is_demo = ev_type in ("demonstrated", "project", "work experience", "contextual") or any(
            k in sec_low for k in ("project", "experience", "intern", "achiev", "responsib")
        )
        ev_text = item.evidence.strip() or item.original_skill_name
        if item.context_of_usage.strip():
            ev_text = f"{ev_text} ({item.context_of_usage.strip()})"
        _add_record(
            orig=item.original_skill_name,
            evidence=ev_text,
            section=item.section or "Resume",
            is_demonstrated=is_demo,
            is_certification=is_cert,
            explicit_norm=item.normalized_skill_name.strip(),
        )

    # 2. Listed technical skills & soft skills
    for skill in extracted_resume.technical_skills:
        _add_record(skill, f"Listed in Technical Skills: {skill}", "Technical Skills", False, False)
    for skill in extracted_resume.soft_skills:
        _add_record(skill, f"Listed in Soft Skills: {skill}", "Soft Skills", False, False)

    # 3. Project technologies & descriptions
    for proj in extracted_resume.projects:
        pname = proj.project_name or "Project"
        for tech in proj.technologies_used:
            _add_record(tech, f"Project '{pname}': used {tech}", "Projects", True, False)

    # 4. Certifications
    for cert in extracted_resume.certifications:
        _add_record(cert, f"Certification: {cert}", "Certifications", False, True)

    # 5. Searchable text blocks (sentence/bullet level) with practical-demonstration tag
    evidence_texts: list[tuple[str, str, bool]] = []
    for item in extracted_resume.skill_evidence:
        if item.evidence:
            is_demo = (item.evidence_type or "").lower() in (
                "demonstrated", "project", "work experience", "contextual"
            )
            evidence_texts.append((item.evidence, item.section or "Resume", is_demo))
    for work in extracted_resume.work_experience:
        header = f"{work.job_title or ''} at {work.company_name or ''}".strip()
        for resp in work.responsibilities:
            evidence_texts.append((f"{header}: {resp}".strip(": "), "Work Experience", True))
        if work.source_evidence:
            evidence_texts.append((work.source_evidence, "Work Experience", True))
    for proj in extracted_resume.projects:
        snippet = " — ".join(
            p
            for p in (
                proj.project_name,
                proj.description,
                proj.candidate_contribution,
                ", ".join(proj.technologies_used),
            )
            if p
        )
        if snippet:
            evidence_texts.append((snippet, "Projects", True))
    for intern in extracted_resume.internships:
        evidence_texts.append((intern, "Internships", True))
    for ach in extracted_resume.achievements:
        evidence_texts.append((ach, "Achievements", True))
    for cert in extracted_resume.certifications:
        evidence_texts.append((cert, "Certifications", False))
    for skill in extracted_resume.technical_skills:
        evidence_texts.append((skill, "Technical Skills", False))
    for skill in extracted_resume.soft_skills:
        evidence_texts.append((skill, "Soft Skills", False))

    return records, evidence_texts


def _light_stem(token: str) -> str:
    """Lightweight domain-agnostic suffix reduction for Level 4 morphological matching."""
    if len(token) <= 4:
        return token
    for suffix in ("ation", "ition", "ment", "ness", "ing", "ied", "ies", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            return token[: -len(suffix)]
    return token


def _dynamic_concept_tokens(text: str) -> set[str]:
    """Extract normalized meaningful domain tokens/stems for unfamiliar skills."""
    raw_tokens = re.findall(r"[a-z0-9+#.-]{2,}", text.lower())
    return {
        _light_stem(t)
        for t in raw_tokens
        if t not in _STOPWORDS and not t.isdigit() and len(t) >= 3
    }


def _semantic_sentence_overlap(query_text: str, snippet_text: str) -> float:
    """Compute lightweight normalized conceptual/stem similarity in [0.0, 1.0]."""
    q_tokens = _dynamic_concept_tokens(query_text)
    s_tokens = _dynamic_concept_tokens(snippet_text)
    if not q_tokens or not s_tokens:
        return 0.0
    common = q_tokens & s_tokens
    if not common:
        return 0.0
    # Combine recall of JD requirement concepts with cosine balance
    recall = len(common) / len(q_tokens)
    cosine = len(common) / math.sqrt(len(q_tokens) * len(s_tokens))
    return min(1.0, (0.65 * recall) + (0.35 * cosine))


def _match_direct_exact_or_alias(
    jd_skill: str,
    is_mandatory: bool,
    cand_records: list[_CandidateEvidenceRecord],
    evidence_texts: list[tuple[str, str, bool]],
    context_text_lower: str,
    config: SkillScoringConfig,
) -> tuple[SkillMatchItem | None, str | None]:
    """Level 1 Exact -> Normalized Text (spacing/punctuation/Unicode/joined) -> Controlled Alias."""
    raw_jd_lower = jd_skill.strip().lower()
    spaced_jd = _normalize_spaced_key(jd_skill)
    compact_jd = _compact_skill_key(jd_skill)
    norm_jd = normalize_skill_token(jd_skill, context_text_lower)

    # Level 1: Exact Match (raw stripped lowercase equality)
    exact_hits = [rec for rec in cand_records if rec.original_skill.strip().lower() == raw_jd_lower]
    if exact_hits:
        best = next((r for r in exact_hits if r.is_demonstrated), exact_hits[0])
        sources = list(dict.fromkeys(r.section for r in exact_hits))
        return (
            SkillMatchItem(
                jd_skill=jd_skill,
                resume_skill=best.original_skill,
                normalized_jd_skill=norm_jd,
                normalized_resume_skill=best.norm_skill,
                match_type="exact",
                match_classification="exact_match",
                relationship_type="exact",
                evidence_classification=best.classification,
                validation_status="validated",
                similarity_score=1.0,
                evidence=best.evidence,
                section=best.section,
                supporting_evidence_items=[best.original_skill],
                evidence_sources=sources,
                explanation=f"Exact match '{best.original_skill}' found in {', '.join(sources)}.",
                is_mandatory=is_mandatory,
                confidence=1.0,
                requirement_score=round(config.exact_credit * 100.0, 1),
                credit_weight=config.exact_credit,
            ),
            best.token_key,
        )

    # Level 1b: Normalized Text Match (whitespace, Unicode, hyphen/dot/underscore, CamelCase/joined)
    norm_text_hits = []
    for rec in cand_records:
        if _is_forbidden_conflict(norm_jd, rec.norm_skill):
            continue
        spaced_cand = _normalize_spaced_key(rec.original_skill)
        compact_cand = _compact_skill_key(rec.original_skill)
        if spaced_cand == spaced_jd or (
            len(compact_jd) >= 4 and len(compact_cand) >= 4 and compact_cand == compact_jd
        ):
            norm_text_hits.append(rec)

    if norm_text_hits:
        best = next((r for r in norm_text_hits if r.is_demonstrated), norm_text_hits[0])
        sources = list(dict.fromkeys(r.section for r in norm_text_hits))
        return (
            SkillMatchItem(
                jd_skill=jd_skill,
                resume_skill=best.original_skill,
                normalized_jd_skill=norm_jd,
                normalized_resume_skill=best.norm_skill,
                match_type="normalized_text",
                match_classification="normalized_text_match",
                relationship_type="normalized_text",
                evidence_classification=best.classification,
                validation_status="validated",
                similarity_score=1.0,
                evidence=best.evidence,
                section=best.section,
                supporting_evidence_items=[best.original_skill],
                evidence_sources=sources,
                explanation=(
                    f"Normalized spacing/formatting match '{best.original_skill}' aligned cleanly with '{jd_skill}' "
                    f"in {', '.join(sources)}."
                ),
                is_mandatory=is_mandatory,
                confidence=1.0,
                requirement_score=round(config.normalized_text_credit * 100.0, 1),
                credit_weight=config.normalized_text_credit,
            ),
            best.token_key,
        )

    # Level 2a: Controlled Alias / Normalized Match across candidate records
    alias_hits = [
        rec
        for rec in cand_records
        if not _is_forbidden_conflict(norm_jd, rec.norm_skill) and rec.norm_skill == norm_jd
    ]
    if alias_hits:
        best = next((r for r in alias_hits if r.is_demonstrated), alias_hits[0])
        sources = list(dict.fromkeys(r.section for r in alias_hits))
        return (
            SkillMatchItem(
                jd_skill=jd_skill,
                resume_skill=best.original_skill,
                normalized_jd_skill=norm_jd,
                normalized_resume_skill=best.norm_skill,
                match_type="alias",
                match_classification="alias_match",
                relationship_type="alias",
                evidence_classification=best.classification,
                validation_status="validated",
                similarity_score=1.0,
                evidence=best.evidence,
                section=best.section,
                supporting_evidence_items=[best.original_skill],
                evidence_sources=sources,
                explanation=(
                    f"Normalized alias match '{best.original_skill}' mapped cleanly to '{jd_skill}' "
                    f"from {', '.join(sources)}."
                ),
                is_mandatory=is_mandatory,
                confidence=1.0,
                requirement_score=round(config.alias_credit * 100.0, 1),
                credit_weight=config.alias_credit,
            ),
            best.token_key,
        )

    # Level 2b: Explicit bounded appearance inside Work/Project descriptions
    if len(norm_jd) >= 2 and norm_jd not in ("c", "r"):
        search_phrases = {norm_jd, spaced_jd} | {
            k for k, v in _SKILL_ALIASES.items() if v == norm_jd and len(k) >= 2
        }
        if len(compact_jd) >= 5:
            search_phrases.add(compact_jd)
        for g_alias, (target, _, _) in _CONTEXT_GATED_ALIASES.items():
            if target == norm_jd and normalize_skill_token(g_alias, context_text_lower) == norm_jd:
                search_phrases.add(g_alias)

        for snippet, section, is_demo in evidence_texts:
            low = _normalize_spaced_key(snippet)
            for phrase in search_phrases:
                if _phrase_in_text_boundary(phrase, low):
                    if norm_jd == "sql" and _phrase_in_text_boundary("nosql", low) and not _phrase_in_text_boundary("sql queries", low):
                        continue
                    classification: EvidenceClassification = (
                        "B_demonstrated" if is_demo else "A_listed"
                    )
                    m_type: str = "normalized_text" if phrase == compact_jd and " " in jd_skill else "alias"
                    return (
                        SkillMatchItem(
                            jd_skill=jd_skill,
                            resume_skill=phrase,
                            normalized_jd_skill=norm_jd,
                            normalized_resume_skill=normalize_skill_token(phrase, context_text_lower),
                            match_type=m_type,  # type: ignore[arg-type]
                            match_classification="normalized_text_match" if m_type == "normalized_text" else "alias_match",
                            relationship_type="normalized_text" if m_type == "normalized_text" else "alias",
                            evidence_classification=classification,
                            validation_status="validated",
                            similarity_score=1.0,
                            evidence=snippet,
                            section=section,
                            supporting_evidence_items=[phrase],
                            evidence_sources=[section],
                            explanation=(
                                f"Verified '{phrase}' (equivalent to '{jd_skill}') inside {section}."
                            ),
                            is_mandatory=is_mandatory,
                            confidence=0.95,
                            requirement_score=round(config.alias_credit * 100.0, 1),
                            credit_weight=config.alias_credit,
                        ),
                        norm_jd,
                    )

    return None, None


@lru_cache(maxsize=8192)
def _osa_distance(a: str, b: str) -> int:
    """Compute Optimal String Alignment (restricted Damerau-Levenshtein) edit distance."""
    la, lb = len(a), len(b)
    if a == b:
        return 0
    if la == 0:
        return lb
    if lb == 0:
        return la

    dp = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        dp[i][0] = i
    for j in range(lb + 1):
        dp[0][j] = j

    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            best = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                best = min(best, dp[i - 2][j - 2] + cost)
            dp[i][j] = best
    return dp[la][lb]


@lru_cache(maxsize=1)
def _known_canonical_skill_set() -> frozenset[str]:
    """Build immutable set of known canonical skill identifiers to guard against false typos."""
    known: set[str] = set(_SKILL_ALIASES.values()) | set(SKILL_TAXONOMY.keys())
    known.update(t for t, _, _ in _CONTEXT_GATED_ALIASES.values())
    for node in SKILL_TAXONOMY.values():
        known.update(node.subskills)
        known.update(node.tools)
        known.update(node.methodologies)
        known.update(node.certifications)
    for x, y in _DISTINCT_CONFLICT_PAIRS:
        known.add(x)
        known.add(y)
    return frozenset(known)


def _compute_fuzzy_pair_metrics(a: str, b: str) -> tuple[float, int]:
    """Compute combined OSA + SequenceMatcher similarity ratio and edit distance."""
    if not a or not b:
        return 0.0, max(len(a), len(b))
    dist = _osa_distance(a, b)
    max_len = max(len(a), len(b))
    osa_sim = 1.0 - (dist / max_len)
    seq_sim = SequenceMatcher(None, a, b).ratio()
    return round((0.5 * osa_sim) + (0.5 * seq_sim), 4), dist


def _passes_multiword_token_guard(spaced_jd: str, spaced_cand: str) -> bool:
    """Prevent unrelated multi-word phrases (e.g. 'machine learning' vs 'mechanical engineering') from fuzzy matching."""
    w_jd = [w for w in spaced_jd.split() if len(w) >= 2]
    w_cand = [w for w in spaced_cand.split() if len(w) >= 2]
    if len(w_jd) >= 2 and len(w_cand) >= 2:
        if abs(len(w_jd) - len(w_cand)) > 1:
            return False
        word_sims: list[float] = []
        for wt in w_jd:
            best_w = max(_compute_fuzzy_pair_metrics(wt, wc)[0] for wc in w_cand)
            word_sims.append(best_w)
        if min(word_sims) < 0.65 or (sum(word_sims) / len(word_sims)) < 0.78:
            return False
    return True


def _match_fuzzy_spelling(
    jd_skill: str,
    is_mandatory: bool,
    cand_records: list[_CandidateEvidenceRecord],
    context_text_lower: str,
    config: SkillScoringConfig,
) -> tuple[SkillMatchItem | None, bool]:
    """Validated fuzzy spelling matcher returning (SkillMatchItem, is_confirmed).

    Never matches <=3-char names, forbidden conflict pairs, known distinct canonical skills,
    or low-confidence pairs; marks borderline cases as 'uncertain' (needs_review, 0 credit).
    """
    norm_jd = normalize_skill_token(jd_skill, context_text_lower)
    spaced_jd = _normalize_spaced_key(jd_skill)
    compact_jd = _compact_skill_key(jd_skill)

    if len(compact_jd) < 4:
        return None, False

    known_skills = _known_canonical_skill_set()
    best_candidate: tuple[float, int, _CandidateEvidenceRecord, str, str] | None = None

    for rec in cand_records:
        if _is_forbidden_conflict(norm_jd, rec.norm_skill):
            continue

        spaced_cand = _normalize_spaced_key(rec.original_skill)
        compact_cand = _compact_skill_key(rec.original_skill)
        if len(compact_cand) < 4:
            continue

        # Never treat a DIFFERENT valid known skill/tool (e.g., PyTorch != TensorFlow) as a spelling typo.
        if rec.norm_skill in known_skills and rec.norm_skill != norm_jd:
            continue

        # Length ratio guard
        min_l = min(len(compact_jd), len(compact_cand))
        max_l = max(len(compact_jd), len(compact_cand))
        if (min_l / max_l) < 0.65 or abs(len(compact_jd) - len(compact_cand)) > 2:
            continue

        # Short-token first-letter guard (prevents arbitrary 4-5 char substitutions)
        if max_l < 8 and compact_jd[0] != compact_cand[0]:
            continue

        # Multi-word TokenGuard
        if not _passes_multiword_token_guard(spaced_jd, spaced_cand):
            continue

        sim_compact, dist_compact = _compute_fuzzy_pair_metrics(compact_jd, compact_cand)
        sim_spaced, dist_spaced = _compute_fuzzy_pair_metrics(spaced_jd, spaced_cand)
        if sim_compact >= sim_spaced:
            sim, dist, cand_form = sim_compact, dist_compact, compact_cand
        else:
            sim, dist, cand_form = sim_spaced, dist_spaced, spaced_cand

        if sim < config.fuzzy_uncertain_min:
            continue

        if best_candidate is None or sim > best_candidate[0]:
            best_candidate = (sim, dist, rec, cand_form, spaced_cand)

    if best_candidate is None:
        return None, False

    sim, dist, rec, _, spaced_cand = best_candidate
    max_compact_len = max(len(compact_jd), len(_compact_skill_key(rec.original_skill)))

    # Ambiguity check: does the candidate string ALSO look nearly as close to another OTHER known skill?
    ambiguous_with_other = False
    cand_compact = _compact_skill_key(rec.original_skill)
    for other_skill in known_skills:
        if other_skill == norm_jd or len(other_skill) < 4:
            continue
        other_compact = _compact_skill_key(other_skill)
        if abs(len(cand_compact) - len(other_compact)) > 2:
            continue
        other_sim, _ = _compute_fuzzy_pair_metrics(cand_compact, other_compact)
        if other_sim >= sim - 0.03 and other_sim >= config.fuzzy_uncertain_min:
            ambiguous_with_other = True
            break

    is_confirmed = False
    if not ambiguous_with_other:
        if max_compact_len <= 7:
            is_confirmed = (dist <= 1) and (sim >= config.fuzzy_short_threshold)
        else:
            is_confirmed = (dist <= 2) and (sim >= config.fuzzy_long_threshold)

    if is_confirmed:
        sim_span = max(0.01, 1.0 - config.fuzzy_short_threshold)
        credit = round(
            min(
                config.fuzzy_spelling_max_credit,
                config.fuzzy_spelling_base_credit
                + (config.fuzzy_spelling_max_credit - config.fuzzy_spelling_base_credit)
                * min(1.0, max(0.0, (sim - config.fuzzy_short_threshold) / sim_span)),
            ),
            4,
        )
        return (
            SkillMatchItem(
                jd_skill=jd_skill,
                resume_skill=rec.original_skill,
                normalized_jd_skill=norm_jd,
                normalized_resume_skill=spaced_cand,
                match_type="fuzzy_spelling",
                match_classification="fuzzy_spelling_match",
                relationship_type="fuzzy_spelling",
                evidence_classification=rec.classification,
                validation_status="validated",
                similarity_score=sim,
                evidence=rec.evidence,
                section=rec.section,
                supporting_evidence_items=[rec.original_skill],
                evidence_sources=[rec.section],
                explanation=(
                    f"Minor spelling variation: '{rec.original_skill}' validated as '{jd_skill}' "
                    f"(similarity {round(sim * 100, 1)}%, edit distance {dist}) from {rec.section}."
                ),
                is_mandatory=is_mandatory,
                confidence=round(sim, 2),
                requirement_score=round(credit * 100.0, 1),
                credit_weight=credit,
            ),
            True,
        )

    # Uncertain / ambiguous fuzzy candidate: surface for manual review without inflating score!
    return (
        SkillMatchItem(
            jd_skill=jd_skill,
            resume_skill=rec.original_skill,
            normalized_jd_skill=norm_jd,
            normalized_resume_skill=spaced_cand,
            match_type="uncertain",
            match_classification="uncertain_match",
            relationship_type="fuzzy_spelling",
            evidence_classification="E_insufficient_info",
            validation_status="needs_review",
            similarity_score=sim,
            evidence=rec.evidence,
            section=rec.section,
            supporting_evidence_items=[rec.original_skill],
            evidence_sources=[rec.section],
            explanation=(
                f"Uncertain spelling similarity between '{rec.original_skill}' and '{jd_skill}' "
                f"({round(sim * 100, 1)}%); marked for manual HR review."
            ),
            is_mandatory=is_mandatory,
            confidence=round(sim, 2),
            requirement_score=0.0,
            credit_weight=0.0,
        ),
        False,
    )


def _match_level3_taxonomy(
    jd_skill: str,
    is_mandatory: bool,
    cand_records: list[_CandidateEvidenceRecord],
    evidence_texts: list[tuple[str, str, bool]],
    context_text_lower: str,
    consumed_tokens: set[str],
    config: SkillScoringConfig,
) -> tuple[SkillMatchItem | None, str | None]:
    """Level 3: Parent/Subskill/Tool/Methodology/Certification/Related matching."""
    norm_jd = normalize_skill_token(jd_skill, context_text_lower)
    node = SKILL_TAXONOMY.get(norm_jd)
    if node is None:
        return None, None

    # Gather all typed children of this taxonomy node
    typed_children: list[tuple[str, TaxonomyRelationType]] = (
        [(normalize_skill_token(s, context_text_lower), "subskill") for s in node.subskills]
        + [(normalize_skill_token(s, context_text_lower), "tool") for s in node.tools]
        + [(normalize_skill_token(s, context_text_lower), "methodology") for s in node.methodologies]
        + [(normalize_skill_token(s, context_text_lower), "certification") for s in node.certifications]
        + [(normalize_skill_token(s, context_text_lower), "related_skill") for s in node.related_skills]
    )
    child_lookup: dict[str, TaxonomyRelationType] = {}
    for tok, rel in typed_children:
        if tok and tok not in child_lookup:
            child_lookup[tok] = rel

    matched_evidence: list[tuple[str, str, TaxonomyRelationType, str, str, bool, bool]] = []
    seen_child_norms: set[str] = set()

    # Check structured candidate records first
    for rec in cand_records:
        if _is_forbidden_conflict(norm_jd, rec.norm_skill):
            continue
        if rec.norm_skill in child_lookup and rec.norm_skill not in seen_child_norms:
            rel_type = "certification" if rec.is_certification else child_lookup[rec.norm_skill]
            matched_evidence.append(
                (
                    rec.original_skill,
                    rec.norm_skill,
                    rel_type,
                    rec.section,
                    rec.evidence,
                    rec.is_demonstrated,
                    rec.is_certification,
                )
            )
            seen_child_norms.add(rec.norm_skill)

    # Check listed/project/certification snippets ONLY for explicit subskill/tool/cert terms
    # (Work-sentence contextual cues stay in Level 4 so descriptive evidence stays distinguishable).
    for snippet, section, is_demo in evidence_texts:
        low = snippet.lower()
        if any(_phrase_in_text_boundary(excl, low) for excl in node.conflict_exclusions):
            continue
        for child_tok, rel_type in child_lookup.items():
            if child_tok in seen_child_norms or len(child_tok) < 3:
                continue
            if _phrase_in_text_boundary(child_tok, low):
                # If phrase came from Work Experience/Projects descriptive sentence and not Skills list,
                # skip here if it's purely a cue better evaluated in Level 4—Wait: subskills demonstrated
                # in Projects/Work Experience ARE strong Level 3 Parent/Subskill evidence!
                # Keep contextual_cues for Level 4.
                is_cert = rel_type == "certification" or "certif" in section.lower()
                matched_evidence.append(
                    (
                        child_tok,
                        child_tok,
                        rel_type,
                        section,
                        snippet,
                        is_demo,
                        is_cert,
                    )
                )
                seen_child_norms.add(child_tok)

    if not matched_evidence:
        return None, None

    # Compute requirement credit respecting subskill breadth, practical proof, & anti-double-counting
    non_related = [m for m in matched_evidence if m[2] != "related_skill"]
    only_related = len(non_related) == 0
    only_certs = bool(non_related) and all(m[6] for m in non_related)

    reused_count = sum(1 for m in matched_evidence if m[1] in consumed_tokens)
    fresh_count = len(matched_evidence) - reused_count
    effective_units = fresh_count + (config.reused_evidence_discount * reused_count)
    shared_adjusted = reused_count > 0

    any_demonstrated = any(m[5] for m in matched_evidence)
    sources = list(dict.fromkeys(m[3] for m in matched_evidence))
    supporting_labels = [m[0] for m in matched_evidence]
    primary = matched_evidence[0]

    if only_related:
        base_credit = min(config.related_skill_credit, 0.25 + 0.10 * len(matched_evidence))
        rel_primary: TaxonomyRelationType = "related_skill"
        quality_note = "Related skill evidence only (does not establish full parent proficiency)."
    elif only_certs:
        base_credit = min(config.certification_only_cap, 0.35 + 0.05 * len(non_related))
        rel_primary = "certification"
        quality_note = "Certification evidence found (indicates training rather than practical execution)."
    elif len(non_related) == 1:
        # Single tool or subskill (e.g., AutoCAD alone) cannot prove complete parent proficiency
        single_bonus = 0.05 if any_demonstrated else 0.0
        base_credit = min(config.subskill_single_tool_cap, 0.48 + single_bonus)
        rel_primary = non_related[0][2]
        quality_note = (
            f"Partial single-{rel_primary} evidence ('{non_related[0][0]}') for '{jd_skill}'; "
            "does not imply full parent proficiency alone."
        )
    else:
        # Multiple distinct subskills/tools/methodologies: scale in [0.70, 0.90]
        breadth_progress = min(1.0, (len(non_related) - 2) / 3.0)
        demo_bonus = 0.05 if any_demonstrated else 0.0
        raw_strong = (
            config.subskill_strong_min
            + (config.subskill_strong_max - config.subskill_strong_min) * (0.55 * breadth_progress)
            + demo_bonus
        )
        base_credit = min(config.subskill_strong_max, max(config.subskill_strong_min, raw_strong))
        rel_primary = "subskill"
        quality_note = (
            f"Strong subskill/tool coverage ({len(non_related)} distinct items: "
            f"{', '.join(supporting_labels[:5])}) supporting '{jd_skill}'."
        )

    # Apply anti-double-counting discount factor when overlapping child JD skills were already scored
    if shared_adjusted and matched_evidence:
        overlap_factor = effective_units / len(matched_evidence)
        final_credit = round(max(0.25, base_credit * (0.45 + 0.55 * overlap_factor)), 4)
        adj_note = (
            f"Anti-double-counting applied for '{jd_skill}': "
            f"{reused_count}/{len(matched_evidence)} evidence item(s) already credited to standalone JD skills."
        )
    else:
        final_credit = round(base_credit, 4)
        adj_note = None

    classification: EvidenceClassification = "B_demonstrated" if any_demonstrated else "A_listed"
    explanation = (
        f"{quality_note} Found in {', '.join(sources)}."
        + (" [Discounted for shared child skill credit]" if shared_adjusted else "")
    )

    return (
        SkillMatchItem(
            jd_skill=jd_skill,
            resume_skill=", ".join(supporting_labels[:4]),
            match_type="subskill",
            relationship_type=rel_primary,
            evidence_classification=classification,
            evidence=primary[4],
            section=", ".join(sources),
            supporting_evidence_items=supporting_labels,
            evidence_sources=sources,
            explanation=explanation,
            is_mandatory=is_mandatory,
            confidence=round(min(0.95, max(0.4, final_credit)), 2),
            requirement_score=round(final_credit * 100.0, 1),
            credit_weight=final_credit,
            shared_evidence_adjusted=shared_adjusted,
        ),
        adj_note,
    )


def _match_level4_contextual(
    jd_skill: str,
    is_mandatory: bool,
    evidence_texts: list[tuple[str, str, bool]],
    context_text_lower: str,
    config: SkillScoringConfig,
    jd_context_hints: dict[str, str] | None = None,
) -> tuple[SkillMatchItem | None, TaxonomyRelationshipSuggestion | None]:
    """Level 4: Universal department-independent contextual & semantic sentence matching."""
    norm_jd = normalize_skill_token(jd_skill, context_text_lower)
    node = SKILL_TAXONOMY.get(norm_jd)

    # 4a: Taxonomy contextual description cues (when defined)
    if node and node.contextual_cues:
        matched_cues: list[tuple[str, str, str, bool]] = []
        for snippet, section, is_demo in evidence_texts:
            low = snippet.lower()
            if any(_phrase_in_text_boundary(excl, low) for excl in node.conflict_exclusions):
                continue
            for cue in node.contextual_cues:
                if _phrase_in_text_boundary(cue, low):
                    matched_cues.append((cue, snippet, section, is_demo))
                    break
        if matched_cues:
            best_cue, best_snippet, best_sec, any_demo = matched_cues[0]
            sources = list(dict.fromkeys(m[2] for m in matched_cues))
            cues_used = list(dict.fromkeys(m[0] for m in matched_cues))
            credit = config.contextual_max if (len(matched_cues) >= 2 or any_demo) else (
                (config.contextual_min + config.contextual_max) / 2.0
            )
            credit = min(config.contextual_max, max(config.contextual_min, credit))
            return (
                SkillMatchItem(
                    jd_skill=jd_skill,
                    resume_skill=best_cue,
                    match_type="contextual",
                    relationship_type="contextual",
                    evidence_classification="C_inferred_context" if not any_demo else "B_demonstrated",
                    evidence=best_snippet,
                    section=best_sec,
                    supporting_evidence_items=cues_used,
                    evidence_sources=sources,
                    explanation=(
                        f"Contextual evidence in {best_sec} demonstrates practical '{jd_skill}' capability "
                        f"via {', '.join(cues_used[:3])}."
                    ),
                    is_mandatory=is_mandatory,
                    confidence=round(credit, 2),
                    requirement_score=round(credit * 100.0, 1),
                    credit_weight=round(credit, 4),
                ),
                None,
            )

    # 4b: Dynamic universal contextual matcher for unfamiliar / custom terminology across any department.
    # Never trigger on bare 1-word language/tool names so negative tech pairs never false-match.
    req_tokens = _dynamic_concept_tokens(jd_skill)
    extra_context = (jd_context_hints or {}).get(norm_jd, "")
    enriched_query = f"{jd_skill} {extra_context}".strip()
    is_single_token_name = len(jd_skill.strip().split()) <= 1 and norm_jd not in SKILL_TAXONOMY

    if is_single_token_name and not extra_context:
        return None, None

    best_score = 0.0
    best_match: tuple[str, str, bool, list[str]] | None = None

    for snippet, section, is_demo in evidence_texts:
        # Prefer actual descriptive work/project/achievement sentences over single-word skill tags
        if len(snippet.split()) < 3:
            continue
        low = snippet.lower()
        # Safety check against mutually distinct technologies
        if any(
            _is_forbidden_conflict(norm_jd, normalize_skill_token(tok, context_text_lower))
            for tok in re.findall(r"[a-z0-9+#.-]+", low)
        ):
            continue

        snip_tokens = _dynamic_concept_tokens(snippet)
        direct_stem_overlap = sorted(req_tokens & snip_tokens)
        enriched_sim = _semantic_sentence_overlap(enriched_query, snippet)

        # Dual gate: Require BOTH concrete stem/concept overlap AND contextual sentence alignment
        if req_tokens and len(direct_stem_overlap) >= 1 and (len(direct_stem_overlap) / len(req_tokens) >= 0.45 or enriched_sim >= 0.42):
            score = min(1.0, (0.6 * (len(direct_stem_overlap) / len(req_tokens))) + (0.4 * enriched_sim))
            if is_demo:
                score = min(1.0, score + 0.08)
            if score > best_score:
                best_score = score
                best_match = (snippet, section, is_demo, direct_stem_overlap)

    if best_match is not None and best_score >= 0.45:
        snippet, section, is_demo, stems = best_match
        credit = round(
            config.contextual_min
            + (config.contextual_max - config.contextual_min) * min(1.0, (best_score - 0.45) / 0.55),
            4,
        )
        suggestion = None
        if node is None:
            suggestion = TaxonomyRelationshipSuggestion(
                parent_skill=jd_skill,
                candidate_evidence=snippet[:160],
                suggested_relation="contextual",
                confidence=round(credit, 2),
                reason=(
                    f"Dynamic contextual match on unfamiliar term '{jd_skill}' via concept stems "
                    f"{stems} in {section}; suggested for HR taxonomy validation."
                ),
            )
        return (
            SkillMatchItem(
                jd_skill=jd_skill,
                resume_skill=" / ".join(stems[:3]),
                match_type="contextual",
                relationship_type="contextual",
                evidence_classification="C_inferred_context" if not is_demo else "B_demonstrated",
                evidence=snippet,
                section=section,
                supporting_evidence_items=[snippet[:120]],
                evidence_sources=[section],
                explanation=(
                    f"Contextual work/project description in {section} aligns with unfamiliar JD requirement '{jd_skill}'."
                ),
                is_mandatory=is_mandatory,
                confidence=round(credit, 2),
                requirement_score=round(credit * 100.0, 1),
                credit_weight=credit,
            ),
            suggestion,
        )

    return None, None


_APPROVED_TAXONOMY_CACHE: dict[str, TaxonomyRelationshipSuggestion] = {}


def reset_taxonomy_suggestion_cache() -> None:
    """Clear validated AI taxonomy suggestion cache (for tests)."""
    _APPROVED_TAXONOMY_CACHE.clear()


def _extract_page_segments(raw_text_full: str) -> list[tuple[int, str]]:
    """Split preserved raw_text_full by '--- Page N ---' markers for evidence page attribution."""
    if not raw_text_full:
        return []
    matches = list(re.finditer(r"---\s*Page\s+(\d+)[^\n]*---", raw_text_full))
    if not matches:
        return [(1, raw_text_full.lower())]
    segments: list[tuple[int, str]] = []
    for i, m in enumerate(matches):
        page_num = int(m.group(1))
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(raw_text_full)
        segments.append((page_num, raw_text_full[start:end].lower()))
    return segments


def _find_page_reference(
    match: SkillMatchItem,
    page_segments: list[tuple[int, str]],
) -> int | None:
    """Resolve 1-based page reference where matched resume evidence appears."""
    if not page_segments:
        return None
    probes = [
        s.strip().lower()
        for s in ([match.evidence] + list(match.supporting_evidence_items) + [match.resume_skill])
        if s and len(s.strip()) >= 2
    ]
    for page_num, seg_text in page_segments:
        for probe in probes:
            if probe in seg_text:
                return page_num
    return page_segments[0][0] if len(page_segments) == 1 else None


def resolve_unknown_skill_with_taxonomy_cache(
    jd_skill: str,
    candidate_skills: list[str],
    context_text_lower: str = "",
) -> TaxonomyRelationshipSuggestion | None:
    """Conditionally suggest & cache unknown skill taxonomy relationships (never calls Gemini if known)."""
    from services.jd_generation.jd_generator import (
        DEFAULT_GEMINI_MODEL,
        call_gemini_structured,
        emit_trace_stage,
        record_gemini_cache_event,
        trace_ai_context,
    )

    norm_jd = normalize_skill_token(jd_skill, context_text_lower)
    if not norm_jd or norm_jd in SKILL_TAXONOMY or not candidate_skills:
        return None

    model_version = (os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    cand_sig = hashlib.sha256(
        "|".join(sorted({normalize_skill_token(s) for s in candidate_skills if s})).encode("utf-8")
    ).hexdigest()[:16]
    cache_key = f"{model_version}:{norm_jd}:{cand_sig}"
    if cache_key in _APPROVED_TAXONOMY_CACHE:
        record_gemini_cache_event("gemini_taxonomy_suggestion", "cache_hit")
        cached_sug = _APPROVED_TAXONOMY_CACHE[cache_key]
        emit_trace_stage(
            stage="Module 2: Taxonomy Resolution",
            operation_name="resolve_unknown_skill_with_taxonomy_cache",
            ai_api_used=False,
            result_source="CACHE",
            input_info={"jd_skill": jd_skill, "candidate_skills_count": len(candidate_skills)},
            execution_info={"api_operation": "taxonomy_cache_lookup"},
            final_result={"relation_type": cached_sug.relation_type, "confidence": cached_sug.confidence},
        )
        return cached_sug

    if (os.getenv("ENABLE_CONDITIONAL_TAXONOMY_AI") or "").strip().lower() != "true":
        return None

    started = time.perf_counter()
    prompt = (
        f"Determine if any candidate skill strictly represents a subskill/tool/methodology of JD requirement '{jd_skill}'. "
        f"Candidate skills: {candidate_skills[:15]}. Never map distinct technologies (Java!=JavaScript, TensorFlow!=PyTorch, SQL!=NoSQL)."
    )
    try:
        with trace_ai_context() as ai_cap:
            raw = call_gemini_structured(
                prompt=prompt,
                response_schema=TaxonomyRelationshipSuggestion,
                temperature=0.0,
            )
        suggestion = TaxonomyRelationshipSuggestion.model_validate(raw)
        if _is_forbidden_conflict(norm_jd, normalize_skill_token(suggestion.candidate_evidence)):
            return None
        _APPROVED_TAXONOMY_CACHE[cache_key] = suggestion
        emit_trace_stage(
            stage="Module 2: Taxonomy Resolution",
            operation_name="resolve_unknown_skill_with_taxonomy_cache",
            ai_api_used=True,
            result_source="LIVE_API",
            input_info={"jd_skill": jd_skill, "candidate_skills": candidate_skills[:15]},
            prompt_info={"rendered_prompt": prompt, "response_schema": "TaxonomyRelationshipSuggestion", "temperature": 0.0},
            execution_info={**ai_cap, "api_operation": "client.models.generate_content", "duration_ms": round((time.perf_counter() - started) * 1000, 2)},
            output_info={"raw_parsed_json": raw},
            final_result={"relation_type": suggestion.relation_type, "candidate_evidence": suggestion.candidate_evidence},
        )
        return suggestion
    except Exception:
        return None


def _build_jd_requirement_hints(approved_jd: JobDescription) -> dict[str, str]:
    """Extract supporting requirement descriptions from JD core_skills/domain_skills/responsibilities."""
    hints: dict[str, str] = {}
    for line in list(approved_jd.core_skills) + list(approved_jd.domain_skills):
        if ":" in line:
            head, desc = line.split(":", 1)
            norm = normalize_skill_token(head)
            if norm:
                hints[norm] = desc.strip()
    return hints


def interpret_jd_requirements(approved_jd: JobDescription) -> JDInterpretedRequirements:
    """Decompose compound JD prose and categorize skills, subskills, tools, certs, and soft skills."""
    known_terms: dict[str, str] = {}
    for canonical in set(_SKILL_ALIASES.values()) | set(SKILL_TAXONOMY.keys()):
        if len(canonical) >= 3:
            known_terms[canonical] = canonical.title() if canonical.islower() else canonical
    for node in SKILL_TAXONOMY.values():
        for term in node.subskills + node.tools + node.methodologies + node.certifications:
            if len(term) >= 3:
                known_terms.setdefault(term, term.title() if term.islower() else term)

    # Gather prose texts (responsibilities, overview, summary, domain skills)
    prose_blocks = (
        list(approved_jd.responsibilities)
        + [approved_jd.job_overview or "", approved_jd.job_summary or ""]
        + list(approved_jd.domain_skills)
    )
    combined_prose = " ".join(p for p in prose_blocks if p).lower()

    extracted_subskills: list[str] = []
    tools_and_frameworks: list[str] = []
    extracted_certs: list[str] = []
    competencies: list[str] = []

    all_tools = {
        normalize_skill_token(t)
        for node in SKILL_TAXONOMY.values()
        for t in node.tools
    }
    all_certs = {
        normalize_skill_token(c)
        for node in SKILL_TAXONOMY.values()
        for c in node.certifications
    }

    for term_key, label in sorted(known_terms.items(), key=lambda kv: -len(kv[0])):
        if _phrase_in_text_boundary(term_key, combined_prose):
            norm_k = normalize_skill_token(term_key)
            if norm_k in all_certs:
                extracted_certs.append(label)
            elif norm_k in all_tools:
                tools_and_frameworks.append(label)
            else:
                extracted_subskills.append(label)

    # Identify practical competency patterns like "model development", "system design", "data analysis"
    for comp_pat in (
        "model development",
        "developing machine learning models",
        "pipeline development",
        "system design",
        "api development",
        "database design",
        "statistical modeling",
        "risk mitigation",
        "project planning",
        "vendor evaluation",
    ):
        if comp_pat in combined_prose:
            competencies.append(
                "Model Development" if "model" in comp_pat else comp_pat.title()
            )

    mand_raw = list(approved_jd.mandatory_skills or approved_jd.technical_skills)
    # Decompose long sentence-like skill strings cleanly without breaking atomic skills
    expanded_mandatory: list[str] = []
    for raw in mand_raw:
        words = raw.strip().split()
        if len(words) > 5:
            low_raw = raw.lower()
            found_in_clause = [
                label
                for term_key, label in sorted(known_terms.items(), key=lambda kv: -len(kv[0]))
                if _phrase_in_text_boundary(term_key, low_raw)
            ]
            if found_in_clause:
                # Keep primary parent / programming language skills first without blowing up denominator
                for item in deduplicate_skills(found_in_clause)[:4]:
                    expanded_mandatory.append(item)
                continue
        expanded_mandatory.append(raw)

    pref_raw = list(approved_jd.preferred_skills)
    optional_skills = [
        p for p in pref_raw if any(k in p.lower() for k in ("optional", "plus", "bonus"))
    ]
    preferred_clean = [p for p in pref_raw if p not in optional_skills]

    # Collect qualifications/certs if mentioned explicitly in JD qualifications
    for q in list(approved_jd.qualifications) + list(approved_jd.preferred_qualifications):
        q_low = q.lower()
        for cert_key in all_certs:
            if _phrase_in_text_boundary(cert_key, q_low):
                extracted_certs.append(cert_key.upper() if len(cert_key) <= 5 else cert_key.title())

    # Extract soft skills mentioned in JD prose without assuming removed JobDescription fields
    detected_soft_skills: list[str] = list(getattr(approved_jd, "soft_skills", []) or [])
    for soft_kw in (
        "communication",
        "team leadership",
        "leadership",
        "teamwork",
        "collaboration",
        "problem solving",
        "stakeholder management",
        "mentoring",
        "critical thinking",
        "time management",
    ):
        if _phrase_in_text_boundary(soft_kw, combined_prose):
            detected_soft_skills.append(soft_kw.title())

    return JDInterpretedRequirements(
        mandatory_skills=deduplicate_skills(expanded_mandatory),
        preferred_skills=deduplicate_skills(preferred_clean),
        optional_skills=deduplicate_skills(optional_skills),
        subskills_extracted=deduplicate_skills(extracted_subskills),
        practical_competencies=deduplicate_skills(competencies),
        domain_knowledge=deduplicate_skills(approved_jd.domain_skills),
        tools_and_frameworks=deduplicate_skills(tools_and_frameworks),
        soft_skills=deduplicate_skills(detected_soft_skills),
        certifications=deduplicate_skills(extracted_certs),
        educational_qualifications=deduplicate_skills(
            list(approved_jd.qualifications) + list(approved_jd.preferred_qualifications)
        ),
    )


def _evaluate_skill_context_and_years(
    match: SkillMatchItem,
    extracted_resume: ExtractedResume,
    context_text_lower: str,
    config: SkillScoringConfig,
) -> tuple[SkillMatchItem, float]:
    """Evaluate practical depth (listed vs project vs work experience & years) cleanly."""
    search_terms = {
        _normalize_spaced_key(match.jd_skill),
        normalize_skill_token(match.jd_skill, context_text_lower),
        _normalize_spaced_key(match.resume_skill),
        normalize_skill_token(match.resume_skill, context_text_lower),
    }
    search_terms.update(_normalize_spaced_key(s) for s in match.supporting_evidence_items if s)
    search_terms = {t for t in search_terms if len(t) >= 2}

    proj_hits = 0
    for proj in extracted_resume.projects:
        proj_blob = " ".join(
            [
                proj.project_name or "",
                proj.description or "",
                proj.candidate_contribution or "",
                " ".join(proj.technologies_used),
            ]
        ).lower()
        if any(_phrase_in_text_boundary(term, proj_blob) for term in search_terms):
            proj_hits += 1

    work_hits = 0
    evidenced_years = 0.0
    has_duration = False
    for work in extracted_resume.work_experience:
        work_blob = " ".join(
            [work.job_title or "", " ".join(work.responsibilities), work.source_evidence or ""]
        ).lower()
        if any(_phrase_in_text_boundary(term, work_blob) for term in search_terms):
            work_hits += 1
            if work.duration_years is not None and work.duration_years > 0:
                evidenced_years += float(work.duration_years)
                has_duration = True

    if match.evidence_classification == "B_demonstrated" and (proj_hits + work_hits) == 0:
        work_hits = 1

    total_demos = proj_hits + work_hits
    is_cert_only = (
        total_demos == 0
        and any("certif" in s.lower() for s in match.evidence_sources)
    )

    if total_demos >= 2:
        strength = config.multi_demo_strength
        depth_note = f"Practical depth: demonstrated across {proj_hits} project(s) and {work_hits} work role(s)."
    elif total_demos == 1:
        strength = config.single_demo_strength
        depth_note = (
            f"Practical depth: supported by {work_hits} work role(s) and {proj_hits} project(s)."
        )
    elif is_cert_only:
        strength = max(config.listed_only_strength, 0.65)
        depth_note = "Backed by certification mention without direct project/work implementation proof."
    else:
        strength = config.listed_only_strength
        depth_note = "Listed only in skills/summary without explicit project or work-history evidence."

    if has_duration:
        evidenced_years = round(evidenced_years, 1)
        depth_note = f"{depth_note} (~{evidenced_years} yrs role duration linked)."

    effective_credit = round(match.credit_weight * (0.85 + 0.15 * strength), 4)
    updated_explanation = (
        f"{match.explanation} {depth_note}".strip()
        if depth_note not in match.explanation
        else match.explanation
    )
    updated_item = match.model_copy(
        update={
            "evidence_strength": round(strength, 2),
            "experience_years_evidenced": evidenced_years if has_duration else None,
            "explanation": updated_explanation,
            "is_partial_match": bool(
                match.match_type in ("subskill", "contextual", "partial_related")
                or match.credit_weight < 0.90
            ),
            "partial_match_reason": (
                match.partial_match_reason
                or (
                    "Partial credit via parent/subskill or contextual evidence rather than direct naming."
                    if match.match_type in ("subskill", "contextual")
                    else ""
                )
            ),
        }
    )
    return updated_item, effective_credit


def _find_partial_related_framework(
    jd_skill: str,
    is_mandatory: bool,
    cand_records: list[_CandidateEvidenceRecord],
    context_text_lower: str,
    config: SkillScoringConfig,
) -> SkillMatchItem | None:
    """Identify closely related frameworks (e.g. PyTorch/Keras vs TensorFlow) as transparent partial info."""
    norm_jd = normalize_skill_token(jd_skill, context_text_lower)
    rel_info = _RELATED_FRAMEWORK_FAMILIES.get(norm_jd)
    if rel_info is None:
        return None
    related_norms, family_label = rel_info
    matches: list[_CandidateEvidenceRecord] = []
    seen_norms: set[str] = set()
    for rec in sorted(cand_records, key=lambda r: (not r.is_demonstrated, r.original_skill.lower())):
        if rec.norm_skill in related_norms and rec.norm_skill not in seen_norms:
            matches.append(rec)
            seen_norms.add(rec.norm_skill)
    if not matches:
        return None

    primary = matches[0]
    related_labels = [m.original_skill for m in matches]
    combined_label = ", ".join(related_labels)
    any_demo = any(m.is_demonstrated for m in matches)
    sources = list(dict.fromkeys(m.section for m in matches))
    pct = round(config.partial_framework_credit * 100.0, 1)
    return SkillMatchItem(
        jd_skill=jd_skill,
        resume_skill=combined_label,
        normalized_jd_skill=norm_jd,
        normalized_resume_skill=primary.norm_skill,
        match_type="partial_related",
        match_classification="partial_related_match",
        relationship_type="related_skill",
        evidence_classification="B_demonstrated" if any_demo else primary.classification,
        validation_status="needs_review",
        similarity_score=config.partial_framework_credit,
        evidence=primary.evidence,
        section=", ".join(sources),
        supporting_evidence_items=related_labels,
        evidence_sources=sources,
        explanation=(
            f"Partial related technology: Resume demonstrates '{combined_label}' ({family_label}), "
            f"which transfers concepts toward '{jd_skill}' but is NOT equivalent to required '{jd_skill}'."
        ),
        is_mandatory=is_mandatory,
        confidence=round(config.partial_framework_credit, 2),
        requirement_score=pct,
        credit_weight=0.0,
        evidence_strength=config.partial_framework_credit,
        is_partial_match=True,
        partial_match_reason=(
            f"Same {family_label} ecosystem as '{jd_skill}', but '{combined_label}' "
            f"cannot substitute 1:1 for '{jd_skill}'."
        ),
    )


def evaluate_skills_three_level(
    approved_jd: JobDescription,
    extracted_resume: ExtractedResume,
    scoring_config: SkillScoringConfig | None = None,
) -> tuple[
    SkillMatchingDetails,
    list[str],
    list[str],
    list[str],
    list[str],
    list[str],
    float,
    list[str],
]:
    """Compare JD skills against candidate resume using the 4-level universal skill engine."""
    config = scoring_config or SkillScoringConfig()
    notes: list[str] = []
    double_count_notes: list[str] = []
    taxonomy_suggestions: list[TaxonomyRelationshipSuggestion] = []

    interpreted_jd = interpret_jd_requirements(approved_jd)
    jd_mandatory = deduplicate_skills(
        interpreted_jd.mandatory_skills or approved_jd.mandatory_skills or approved_jd.technical_skills
    )
    mandatory_norms = {normalize_skill_token(s) for s in jd_mandatory}

    jd_preferred = [
        s
        for s in deduplicate_skills(approved_jd.preferred_skills)
        if normalize_skill_token(s) not in mandatory_norms
    ]

    context_text_lower = _build_context_text(approved_jd, extracted_resume)
    page_segments = _extract_page_segments(extracted_resume.extraction_quality.raw_text_full)
    cand_records, evidence_texts = _gather_candidate_evidence(
        extracted_resume, context_text_lower
    )
    resume_extracted_skills = deduplicate_skills(
        [rec.original_skill for rec in cand_records]
    )
    jd_hints = _build_jd_requirement_hints(approved_jd)

    all_jd_items: list[tuple[str, bool]] = [(s, True) for s in jd_mandatory] + [
        (s, False) for s in jd_preferred
    ]

    # Pass 1: Evaluate all Level 1 Exact and Level 2 Alias matches first so consumed evidence
    # is tracked before evaluating broader Parent/Subskill requirements (anti-double-counting).
    direct_results: dict[str, SkillMatchItem] = {}
    consumed_tokens: set[str] = set()
    for skill, is_mandatory in all_jd_items:
        match, consumed_tok = _match_direct_exact_or_alias(
            jd_skill=skill,
            is_mandatory=is_mandatory,
            cand_records=cand_records,
            evidence_texts=evidence_texts,
            context_text_lower=context_text_lower,
            config=config,
        )
        if match is not None:
            direct_results[skill] = match
            if consumed_tok:
                consumed_tokens.add(consumed_tok)

    matched_items: list[SkillMatchItem] = []
    partially_matched_items: list[SkillMatchItem] = []
    exact_matches: list[SkillMatchItem] = []
    normalized_text_matches: list[SkillMatchItem] = []
    alias_matches: list[SkillMatchItem] = []
    fuzzy_spelling_matches: list[SkillMatchItem] = []
    subskill_matches: list[SkillMatchItem] = []
    contextual_matches: list[SkillMatchItem] = []
    uncertain_matches: list[SkillMatchItem] = []
    requirement_evaluations: list[SkillMatchItem] = []

    matched_mandatory: list[str] = []
    missing_mandatory: list[str] = []
    matched_preferred: list[str] = []
    missing_preferred: list[str] = []
    mandatory_credit = 0.0
    preferred_credit = 0.0

    ext_status = extracted_resume.extraction_quality.extraction_status
    incomplete_extraction = (
        ext_status in ("partial", "insufficient", "scanned_fallback")
        or extracted_resume.extraction_quality.is_empty_extraction
    )

    # Pass 2: Combine Pass 1 direct hits with Validated Fuzzy Spelling -> Taxonomy Subskill -> Contextual evaluation
    for skill, is_mandatory in all_jd_items:
        match = direct_results.get(skill)
        suggestion: TaxonomyRelationshipSuggestion | None = None
        uncertain_fuzzy_item: SkillMatchItem | None = None

        # 2a. Check Validated Fuzzy Spelling variations (direct equivalent typos take precedence over weak subskills)
        if match is None:
            fuzzy_item, is_confirmed = _match_fuzzy_spelling(
                jd_skill=skill,
                is_mandatory=is_mandatory,
                cand_records=cand_records,
                context_text_lower=context_text_lower,
                config=config,
            )
            if fuzzy_item is not None and is_confirmed:
                match = fuzzy_item
            elif fuzzy_item is not None:
                uncertain_fuzzy_item = fuzzy_item

        # 2b. Check Parent/Subskill taxonomy relationships
        if match is None:
            subskill_match, adj_note = _match_level3_taxonomy(
                jd_skill=skill,
                is_mandatory=is_mandatory,
                cand_records=cand_records,
                evidence_texts=evidence_texts,
                context_text_lower=context_text_lower,
                consumed_tokens=consumed_tokens,
                config=config,
            )
            if subskill_match is not None and subskill_match.shared_evidence_adjusted:
                ctx_match, ctx_suggestion = _match_level4_contextual(
                    jd_skill=skill,
                    is_mandatory=is_mandatory,
                    evidence_texts=evidence_texts,
                    context_text_lower=context_text_lower,
                    config=config,
                    jd_context_hints=jd_hints,
                )
                if ctx_match is not None and ctx_match.credit_weight >= subskill_match.credit_weight:
                    match = ctx_match
                    suggestion = ctx_suggestion
                else:
                    match = subskill_match
                    if adj_note:
                        double_count_notes.append(adj_note)
            else:
                match = subskill_match
                if adj_note:
                    double_count_notes.append(adj_note)

        # 2c. Check Contextual / Semantic evidence
        if match is None:
            ctx_match, suggestion = _match_level4_contextual(
                jd_skill=skill,
                is_mandatory=is_mandatory,
                evidence_texts=evidence_texts,
                context_text_lower=context_text_lower,
                config=config,
                jd_context_hints=jd_hints,
            )
            if ctx_match is not None:
                match = ctx_match
            if suggestion is not None:
                taxonomy_suggestions.append(suggestion)

        if match is not None:
            if not match.normalized_jd_skill:
                match = match.model_copy(
                    update={
                        "normalized_jd_skill": normalize_skill_token(skill, context_text_lower),
                        "normalized_resume_skill": normalize_skill_token(match.resume_skill, context_text_lower),
                    }
                )
            match, effective_credit = _evaluate_skill_context_and_years(
                match=match,
                extracted_resume=extracted_resume,
                context_text_lower=context_text_lower,
                config=config,
            )
            page_ref = _find_page_reference(match, page_segments)
            if page_ref is not None:
                match = match.model_copy(update={"page_reference": page_ref})
            matched_items.append(match)
            if match.is_partial_match:
                partially_matched_items.append(match)
            requirement_evaluations.append(match)
            if is_mandatory:
                matched_mandatory.append(skill)
                mandatory_credit += effective_credit
            else:
                matched_preferred.append(skill)
                preferred_credit += effective_credit

            if match.match_type == "exact":
                exact_matches.append(match)
            elif match.match_type == "normalized_text":
                normalized_text_matches.append(match)
            elif match.match_type == "alias":
                alias_matches.append(match)
            elif match.match_type == "fuzzy_spelling":
                fuzzy_spelling_matches.append(match)
            elif match.match_type == "subskill":
                subskill_matches.append(match)
            elif match.match_type == "contextual":
                contextual_matches.append(match)
        else:
            if is_mandatory:
                missing_mandatory.append(skill)
            else:
                missing_preferred.append(skill)

            partial_rel = _find_partial_related_framework(
                jd_skill=skill,
                is_mandatory=is_mandatory,
                cand_records=cand_records,
                context_text_lower=context_text_lower,
                config=config,
            )
            if partial_rel is not None:
                partially_matched_items.append(partial_rel)

            if uncertain_fuzzy_item is not None:
                uncertain_matches.append(uncertain_fuzzy_item)
                requirement_evaluations.append(uncertain_fuzzy_item)
            elif incomplete_extraction:
                uncertain_item = SkillMatchItem(
                    jd_skill=skill,
                    resume_skill="Unverified (incomplete extraction)",
                    normalized_jd_skill=normalize_skill_token(skill, context_text_lower),
                    normalized_resume_skill="",
                    match_type="uncertain",
                    match_classification="uncertain_match",
                    relationship_type="none",
                    evidence_classification="E_insufficient_info",
                    validation_status="unverified",
                    similarity_score=0.0,
                    evidence=(
                        f"Skill not detected, but PDF extraction was '{ext_status}'; "
                        "do not treat missing text as confirmed absence."
                    ),
                    section="Extraction Quality",
                    explanation="Requires manual review due to incomplete resume extraction coverage.",
                    is_mandatory=is_mandatory,
                    confidence=0.0,
                    requirement_score=0.0,
                    credit_weight=0.0,
                )
                uncertain_matches.append(uncertain_item)
                requirement_evaluations.append(uncertain_item)
            else:
                requirement_evaluations.append(
                    SkillMatchItem(
                        jd_skill=skill,
                        resume_skill="No Evidence Found",
                        normalized_jd_skill=normalize_skill_token(skill, context_text_lower),
                        normalized_resume_skill="",
                        match_type="uncertain",
                        match_classification="no_match",
                        relationship_type="none",
                        evidence_classification="D_no_evidence",
                        validation_status="unverified",
                        similarity_score=0.0,
                        evidence="No matching skill, subskill, or contextual evidence found in resume.",
                        section="None",
                        explanation="No supporting evidence present in extracted resume sections.",
                        is_mandatory=is_mandatory,
                        confidence=0.0,
                        requirement_score=0.0,
                        credit_weight=0.0,
                    )
                )

    if incomplete_extraction and (missing_mandatory or missing_preferred):
        notes.append(
            "PDF extraction reported incomplete text coverage; unfound skills are marked uncertain rather than confirmed absent."
        )
    if double_count_notes:
        notes.extend(double_count_notes)

    all_jd_norms = mandatory_norms | {normalize_skill_token(s) for s in jd_preferred}
    additional_candidate_skills = [
        s
        for s in resume_extracted_skills
        if normalize_skill_token(s, context_text_lower) not in all_jd_norms
    ]

    # Surface partial related frameworks in notes for transparency without crediting missing conflicts
    partial_rel_only = [p for p in partially_matched_items if p.match_type == "partial_related"]
    if partial_rel_only:
        notes.append(
            f"Identified {len(partial_rel_only)} partial related-framework match(es) ({', '.join(p.jd_skill + '~' + p.resume_skill for p in partial_rel_only)}) for HR review only."
        )

    if jd_mandatory and jd_preferred:
        m_ratio = mandatory_credit / len(jd_mandatory)
        p_ratio = preferred_credit / len(jd_preferred)
        skill_ratio = (0.82 * m_ratio) + (0.18 * p_ratio)
        notes.append(
            f"Matched {len(matched_mandatory)}/{len(jd_mandatory)} mandatory and "
            f"{len(matched_preferred)}/{len(jd_preferred)} preferred skills "
            f"({len(exact_matches)} exact, {len(normalized_text_matches)} normalized, "
            f"{len(alias_matches)} alias, {len(fuzzy_spelling_matches)} fuzzy, "
            f"{len(subskill_matches)} subskill, {len(contextual_matches)} contextual)."
        )
    elif jd_mandatory:
        skill_ratio = mandatory_credit / len(jd_mandatory)
        notes.append(
            f"Matched {len(matched_mandatory)}/{len(jd_mandatory)} mandatory skills "
            f"({len(exact_matches)} exact, {len(normalized_text_matches)} normalized, "
            f"{len(alias_matches)} alias, {len(fuzzy_spelling_matches)} fuzzy, "
            f"{len(subskill_matches)} subskill, {len(contextual_matches)} contextual)."
        )
    else:
        skill_ratio = 0.0
        notes.append("No mandatory technical skills specified in JD.")

    total_reqs = len(jd_mandatory) + len(jd_preferred)
    coverage_ratio = round(len(matched_items) / total_reqs, 4) if total_reqs > 0 else 0.0

    details = SkillMatchingDetails(
        jd_required_skills=jd_mandatory + jd_preferred,
        resume_extracted_skills=resume_extracted_skills,
        matched_skills=matched_items,
        partially_matched_skills=partially_matched_items,
        exact_matches=exact_matches,
        normalized_text_matches=normalized_text_matches,
        alias_matches=alias_matches,
        fuzzy_spelling_matches=fuzzy_spelling_matches,
        subskill_matches=subskill_matches,
        contextual_matches=contextual_matches,
        missing_skills=missing_mandatory + missing_preferred,
        uncertain_skills=uncertain_matches,
        requirement_evaluations=requirement_evaluations,
        taxonomy_suggestions=taxonomy_suggestions,
        interpreted_requirements=interpreted_jd,
        skill_coverage_ratio=coverage_ratio,
        double_counting_adjustments=double_count_notes,
    )

    return (
        details,
        matched_mandatory,
        missing_mandatory,
        matched_preferred,
        missing_preferred,
        additional_candidate_skills,
        min(1.0, max(0.0, skill_ratio)),
        notes,
    )


def _parse_min_max_years(range_text: str) -> tuple[float | None, float | None]:
    """Parse '3-5 years' or '5 years' strings into numeric (min, max)."""
    if not range_text:
        return None, None
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", range_text)]
    if not nums:
        return None, None
    if len(nums) == 1:
        return nums[0], nums[0]
    return min(nums[0], nums[1]), max(nums[0], nums[1])


def _score_single_experience_axis(cand_years: float, req_min: float) -> float:
    """Compute a normalized [0.0, 1.0] score for candidate years vs minimum required."""
    if req_min <= 0:
        return 1.0
    if cand_years >= req_min:
        return 1.0
    gap = req_min - cand_years
    if gap <= 1.0:
        return max(0.6, 1.0 - (0.35 * gap))
    return max(0.0, min(0.75, (cand_years / req_min) * 0.75))


_MONTH_MAP: dict[str, int] = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6,
    "jul": 7, "july": 7, "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}


def _parse_ym_token(token: str) -> int | None:
    """Convert 'Jan 2021', '03/2021', '2021', or 'Present' to sequential month integer."""
    t = token.strip().lower()
    if t in ("present", "current", "now", "till date", "ongoing"):
        now = datetime.now(timezone.utc)
        return now.year * 12 + now.month
    m_alpha = re.match(r"([a-z]+)\s*,?\s*(\d{4})$", t)
    if m_alpha and m_alpha.group(1) in _MONTH_MAP:
        return int(m_alpha.group(2)) * 12 + _MONTH_MAP[m_alpha.group(1)]
    m_num = re.match(r"(\d{1,2})[/\-](\d{4})$", t)
    if m_num:
        month = max(1, min(12, int(m_num.group(1))))
        return int(m_num.group(2)) * 12 + month
    m_year = re.match(r"^(19\d{2}|20\d{2})$", t)
    if m_year:
        return int(m_year.group(1)) * 12 + 1
    return None


def _parse_employment_interval(duration_text: str) -> tuple[int, int] | None:
    """Parse date ranges like 'Jan 2020 - Dec 2022' into normalized [start_ym, end_ym]."""
    if not duration_text:
        return None
    parts = re.split(r"\s*(?:-|–|—|to)\s*", duration_text.strip(), maxsplit=1, flags=re.IGNORECASE)
    if len(parts) != 2:
        return None
    start_ym = _parse_ym_token(parts[0])
    end_ym = _parse_ym_token(parts[1])
    if start_ym is None or end_ym is None or end_ym < start_ym:
        return None
    return start_ym, max(start_ym + 1, end_ym)


def _merge_month_intervals(intervals: list[tuple[int, int]]) -> tuple[float, list[str]]:
    """Merge overlapping [start_ym, end_ym] intervals deterministically to prevent double counting."""
    if not intervals:
        return 0.0, []
    sorted_iv = sorted(intervals)
    overlaps: list[str] = []
    merged: list[list[int]] = [[sorted_iv[0][0], sorted_iv[0][1]]]
    for s, e in sorted_iv[1:]:
        prev = merged[-1]
        if s < prev[1]:
            overlaps.append(
                f"Overlapping employment window merged ({s // 12}-{s % 12 or 12:02d} overlaps previous role end)."
            )
            prev[1] = max(prev[1], e)
        else:
            merged.append([s, e])
    total_months = sum(max(1, end - start) for start, end in merged)
    return round(total_months / 12.0, 1), overlaps


def _score_work_entry_jd_relevance(
    work: Any,
    approved_jd: JobDescription,
) -> tuple[float, list[str]]:
    """Measure meaning-based alignment of a work entry to JD responsibilities, skills, and domain."""
    jd_skills_norm = {
        normalize_skill_token(s)
        for s in (
            list(approved_jd.technical_skills)
            + list(approved_jd.mandatory_skills)
            + list(approved_jd.preferred_skills)
        )
        if s and s.strip()
    }
    jd_text = " ".join(
        [approved_jd.job_title, approved_jd.job_overview or "", approved_jd.job_summary or ""]
        + list(approved_jd.responsibilities)
    )
    jd_tokens = _tokenize_keywords(jd_text) | _dynamic_concept_tokens(jd_text)

    work_techs = list(getattr(work, "technologies_used", None) or [])
    role_text = " ".join(
        [work.job_title or "", work.company_name or ""]
        + list(work.responsibilities or [])
        + work_techs
    )
    role_lower = role_text.lower()
    role_tokens = _tokenize_keywords(role_text) | _dynamic_concept_tokens(role_text)

    matched_techs: list[str] = []
    for tech in work_techs:
        if normalize_skill_token(tech) in jd_skills_norm or any(
            sk in normalize_skill_token(tech) for sk in jd_skills_norm if len(sk) >= 3
        ):
            matched_techs.append(tech)
    for sk in jd_skills_norm:
        if sk and _phrase_in_text_boundary(sk, role_lower) and sk not in {m.lower() for m in matched_techs}:
            matched_techs.append(sk)

    overlap = len(jd_tokens & role_tokens)
    overlap_ratio = overlap / max(min(len(jd_tokens), 12), 1)
    tech_ratio = len(matched_techs) / max(min(len(jd_skills_norm), 5), 1) if jd_skills_norm else 0.0

    # Combined semantic + technical responsibility relevance (independent of exact job title string!)
    raw_rel = min(1.0, (0.55 * min(1.0, overlap_ratio * 1.6)) + (0.45 * min(1.0, tech_ratio * 1.4)))
    if matched_techs and overlap >= 2:
        raw_rel = max(raw_rel, 0.85)
    elif matched_techs or overlap >= 2:
        raw_rel = max(raw_rel, 0.65)
    return round(raw_rel, 3), matched_techs


def evaluate_experience_details(
    approved_jd: JobDescription, extracted_resume: ExtractedResume
) -> tuple[float, str, ExperienceEvaluationDetails]:
    """Score candidate relevant & total experience using title-independent meaning & timeline deduplication."""
    req_rel_min, _ = _parse_min_max_years(approved_jd.relevant_experience)
    req_tot_min, _ = _parse_min_max_years(approved_jd.total_experience)
    if req_rel_min is None and req_tot_min is None:
        req_rel_min, _ = _parse_min_max_years(approved_jd.experience)

    cand_rel = extracted_resume.relevant_experience_years
    cand_tot = extracted_resume.total_experience
    supporting_evidence: list[str] = []
    uncertainty_notes: list[str] = []

    if extracted_resume.explicitly_stated_experience:
        supporting_evidence.append(
            f"Stated experience: {extracted_resume.explicitly_stated_experience}"
        )

    ft_intervals: list[tuple[int, int]] = []
    intern_intervals: list[tuple[int, int]] = []
    ft_duration_sum = 0.0
    intern_duration_sum = 0.0
    missing_dates_count = 0
    weighted_relevant_ft_years = 0.0
    scored_ft_years = 0.0

    for work in extracted_resume.work_experience:
        title_low = (work.job_title or "").lower()
        is_intern = "intern" in title_low or "trainee" in title_low
        role_desc = f"{work.job_title or 'Role'} at {work.company_name or 'Company'}"
        rel_factor, matched_techs = _score_work_entry_jd_relevance(work, approved_jd)
        if work.duration_years is not None:
            tech_note = f"; aligned skills/duties: {', '.join(matched_techs[:5])}" if matched_techs else ""
            supporting_evidence.append(f"{role_desc} ({work.duration_years} yrs{tech_note})")
            if is_intern:
                intern_duration_sum += float(work.duration_years)
            else:
                dur = float(work.duration_years)
                ft_duration_sum += dur
                scored_ft_years += dur
                weighted_relevant_ft_years += dur * (1.0 if rel_factor >= 0.75 else rel_factor)
        elif work.employment_duration:
            supporting_evidence.append(f"{role_desc} ({work.employment_duration})")
        else:
            missing_dates_count += 1

        parsed_iv = _parse_employment_interval(work.employment_duration or "")
        if parsed_iv is not None:
            (intern_intervals if is_intern else ft_intervals).append(parsed_iv)

    if extracted_resume.internships and intern_duration_sum == 0.0 and not intern_intervals:
        intern_duration_sum = round(0.5 * len(extracted_resume.internships), 1)
        uncertainty_notes.append(
            f"Detected {len(extracted_resume.internships)} internship entry/entries without exact dates; kept separate from full-time years."
        )

    ft_merged_years, ft_overlaps = _merge_month_intervals(ft_intervals)
    intern_merged_years, intern_overlaps = _merge_month_intervals(intern_intervals)
    overlaps = ft_overlaps + intern_overlaps
    if overlaps:
        uncertainty_notes.extend(overlaps)
    if missing_dates_count > 0 and extracted_resume.work_experience:
        uncertainty_notes.append(
            f"{missing_dates_count} work entry/entries lacked explicit duration or dates."
        )

    effective_ft = ft_merged_years if ft_intervals else round(ft_duration_sum, 1)
    effective_intern = intern_merged_years if intern_intervals else round(intern_duration_sum, 1)

    if cand_tot is None and (effective_ft > 0 or effective_intern > 0):
        is_jd_intern = (approved_jd.job_type or "").strip().lower() == "internship"
        cand_tot = round(effective_ft + (effective_intern if is_jd_intern else 0.5 * effective_intern), 1)
        uncertainty_notes.append(
            "Total experience computed deterministically from timeline (overlapping periods deduplicated; internships distinguished)."
        )
    elif cand_tot is not None and ft_overlaps and effective_ft > 0:
        # Cap inflated concurrent duration when overlaps were merged cleanly
        cand_tot = min(cand_tot, round(effective_ft + 0.5 * effective_intern, 1))

    if cand_rel is None and cand_tot is None:
        summary = "No explicit or calculable work experience duration found in resume."
        uncertainty_notes.append(summary)
        return (
            0.0,
            summary,
            ExperienceEvaluationDetails(
                required_relevant_experience=approved_jd.relevant_experience or approved_jd.experience or "N/A",
                required_total_experience=approved_jd.total_experience or "N/A",
                identified_relevant_experience_years=None,
                identified_total_experience_years=None,
                full_time_experience_years=None,
                internship_experience_years=effective_intern,
                overlapping_periods_detected=overlaps,
                supporting_evidence=supporting_evidence,
                uncertainty_notes=uncertainty_notes,
                experience_ratio=0.0,
            ),
        )

    if cand_rel is None and cand_tot is not None:
        if scored_ft_years > 0:
            meaning_ratio = min(1.0, max(0.25, weighted_relevant_ft_years / scored_ft_years))
            inferred_rel = round(cand_tot * meaning_ratio, 1)
            uncertainty_notes.append(
                f"Relevant years inferred via role/responsibility & technology alignment ({round(meaning_ratio * 100)}% relevant across work entries)."
            )
        else:
            inferred_rel = round(cand_tot * 0.85, 1)
            uncertainty_notes.append(
                "Relevant years not explicitly separated; estimated conservatively at 85% of total experience."
            )
    else:
        inferred_rel = 0.0

    effective_rel = cand_rel if cand_rel is not None else inferred_rel
    effective_tot = cand_tot if cand_tot is not None else effective_rel

    rel_score = (
        _score_single_experience_axis(effective_rel, req_rel_min)
        if req_rel_min is not None
        else 1.0
    )
    tot_score = (
        _score_single_experience_axis(effective_tot, req_tot_min)
        if req_tot_min is not None
        else rel_score
    )

    ratio = min(1.0, max(0.0, (0.7 * rel_score) + (0.3 * tot_score)))
    rel_note = (
        f"{cand_rel} yrs relevant"
        if cand_rel is not None
        else "relevant yrs not explicitly split"
    )
    tot_note = f"{effective_tot} yrs total"
    summary = (
        f"Candidate shows {tot_note} ({rel_note}; full-time: {effective_ft if effective_ft > 0 else effective_tot} yrs, internship: {effective_intern} yrs) vs JD requirement "
        f"(Relevant: {approved_jd.relevant_experience or 'N/A'}, "
        f"Total: {approved_jd.total_experience or 'N/A'})."
    )
    details = ExperienceEvaluationDetails(
        required_relevant_experience=approved_jd.relevant_experience or approved_jd.experience or "N/A",
        required_total_experience=approved_jd.total_experience or "N/A",
        identified_relevant_experience_years=cand_rel if cand_rel is not None else round(effective_rel, 1),
        identified_total_experience_years=cand_tot if cand_tot is not None else round(effective_tot, 1),
        full_time_experience_years=effective_ft if effective_ft > 0 else cand_tot,
        internship_experience_years=effective_intern,
        overlapping_periods_detected=overlaps,
        supporting_evidence=supporting_evidence,
        uncertainty_notes=uncertainty_notes,
        experience_ratio=round(ratio, 4),
    )
    return ratio, summary, details


def evaluate_experience_match(
    approved_jd: JobDescription, extracted_resume: ExtractedResume
) -> tuple[float, str]:
    """Score candidate relevant & total experience against JD ranges."""
    ratio, summary, _ = evaluate_experience_details(approved_jd, extracted_resume)
    return ratio, summary


def _extract_degree_level(text: str) -> int:
    """Return ordinal degree tier: 3=PhD, 2=Masters/MBA/MCA, 1=Bachelors/B.Tech, 0=Other."""
    lower = text.lower()
    if any(k in lower for k in ("ph.d", "phd", "doctorate")):
        return 3
    if any(
        k in lower
        for k in ("master", "m.tech", "mtech", "m.e.", "m.e ", "mca", "mba", "m.sc", "msc", "ms ")
    ):
        return 2
    if any(
        k in lower
        for k in ("bachelor", "b.tech", "btech", "b.e.", "b.e ", "b.sc", "bsc", "bca", "b.com", "bba", "graduate")
    ):
        return 1
    return 0


def _tokenize_keywords(text: str) -> set[str]:
    tokens = re.findall(r"[a-zA-Z0-9+#.-]{2,}", text.lower())
    return {t for t in tokens if t not in _STOPWORDS and not t.isdigit()}


def evaluate_education_match(
    approved_jd: JobDescription, extracted_resume: ExtractedResume
) -> tuple[float, str]:
    """Compare JD qualifications against extracted education entries."""
    jd_quals = [q.strip() for q in approved_jd.qualifications if q.strip()]
    if not jd_quals:
        return 1.0, "No mandatory education requirements specified in JD."

    if not extracted_resume.education:
        return 0.0, "No formal education details were found in the resume."

    jd_text = " ".join(jd_quals)
    jd_level = max((_extract_degree_level(q) for q in jd_quals), default=0)
    jd_tokens = _tokenize_keywords(jd_text)

    cand_texts = [
        " ".join(
            part
            for part in (e.degree or "", e.specialization or "", e.institution or "")
            if part
        )
        for e in extracted_resume.education
    ]
    cand_combined = " ".join(cand_texts)
    cand_level = max((_extract_degree_level(t) for t in cand_texts), default=0)
    cand_tokens = _tokenize_keywords(cand_combined)

    overlap = jd_tokens & cand_tokens
    discipline_ratio = len(overlap) / max(len(jd_tokens), 1)

    if jd_level == 0:
        ratio = max(0.4, min(1.0, discipline_ratio * 1.5))
    elif cand_level >= jd_level:
        ratio = 0.75 + (0.25 * min(1.0, discipline_ratio * 2.0))
    elif cand_level > 0:
        ratio = 0.45 + (0.25 * min(1.0, discipline_ratio * 2.0))
    else:
        ratio = 0.25

    pref_quals = [q.strip() for q in getattr(approved_jd, "preferred_qualifications", []) if q.strip()]
    pref_bonus = 0.0
    if pref_quals:
        pref_tokens = _tokenize_keywords(" ".join(pref_quals))
        if pref_tokens and (pref_tokens & cand_tokens):
            pref_bonus = 0.05

    ratio = min(1.0, max(0.0, ratio + pref_bonus))
    summary = (
        f"Candidate education ({'; '.join(cand_texts[:2])}) compared against "
        f"required qualifications ({'; '.join(jd_quals[:2])})"
        + (f" and preferred qualifications ({'; '.join(pref_quals[:2])})." if pref_quals else ".")
    )
    return ratio, summary


def compute_confidence_indicators(
    *,
    extracted_resume: ExtractedResume,
    skill_details: SkillMatchingDetails,
    semantic_method: str,
    semantic_ratio: float,
    exp_details: ExperienceEvaluationDetails,
) -> ConfidenceIndicators:
    """Compute separate reliability & evidence-completeness metrics without altering match score."""
    eq = extracted_resume.extraction_quality
    ext_conf = float(getattr(eq, "confidence_score", 1.0))

    matched = skill_details.matched_skills
    if matched:
        skill_conf = round(sum(m.confidence for m in matched) / len(matched), 2)
    else:
        skill_conf = 0.40 if not skill_details.jd_required_skills else 0.50
    if skill_details.uncertain_skills:
        skill_conf = round(max(0.25, skill_conf - 0.08 * len(skill_details.uncertain_skills)), 2)

    sem_conf = 0.90 if "gemini_embeddings" in semantic_method else (0.72 if semantic_ratio > 0 else 0.50)

    present_sections = sum(
        1
        for flag in (
            bool(extracted_resume.technical_skills),
            bool(extracted_resume.work_experience or extracted_resume.total_experience is not None),
            bool(extracted_resume.education),
            bool(extracted_resume.projects or extracted_resume.skill_evidence),
        )
        if flag
    )
    completeness = round(present_sections / 4.0, 2)

    review_reasons: list[str] = []
    if eq.is_empty_extraction:
        review_reasons.append("Empty or near-empty extraction result.")
    elif eq.extraction_status in ("partial", "scanned_fallback", "insufficient"):
        review_reasons.append(f"Extraction status is '{eq.extraction_status}'; verify source document.")
    if eq.prompt_injection_detected:
        review_reasons.append("Prompt-injection directive neutralized during extraction.")
    if skill_details.uncertain_skills:
        review_reasons.append(f"{len(skill_details.uncertain_skills)} skill match(es) flagged as uncertain.")
    if exp_details.identified_total_experience_years is None:
        review_reasons.append("Missing work experience dates/duration.")
    if not extracted_resume.education:
        review_reasons.append("Incomplete or missing formal education entries.")

    requires_review = bool(
        review_reasons
        or ext_conf < 0.70
        or skill_conf < 0.65
        or completeness < 0.50
    )
    return ConfidenceIndicators(
        extraction_quality_confidence=round(ext_conf, 2),
        skill_matching_confidence=skill_conf,
        semantic_matching_confidence=round(sem_conf, 2),
        overall_evidence_completeness=completeness,
        requires_manual_hr_review=requires_review,
        review_reasons=review_reasons,
    )


def evaluate_projects_and_responsibilities(
    approved_jd: JobDescription, extracted_resume: ExtractedResume
) -> tuple[float, list[str]]:
    """Score alignment between JD responsibilities and candidate projects/work duties."""
    jd_items = list(approved_jd.responsibilities)
    if not jd_items:
        return 1.0, []

    cand_snippets: list[str] = []
    seen_snippets: set[str] = set()

    def _add_unique_snippet(text: str) -> None:
        cleaned = re.sub(r"\s+", " ", (text or "").strip())
        key = cleaned.lower()
        if cleaned and key not in seen_snippets:
            seen_snippets.add(key)
            cand_snippets.append(cleaned)

    for work in extracted_resume.work_experience:
        role_head = f"{work.job_title or ''} {work.company_name or ''}".strip()
        for resp in work.responsibilities:
            _add_unique_snippet(f"{role_head}: {resp}".strip(": "))
    for proj in extracted_resume.projects:
        techs = ", ".join(proj.technologies_used)
        proj_text = " ".join(
            p
            for p in (proj.project_name, proj.description, proj.candidate_contribution, techs)
            if p
        )
        if proj_text:
            _add_unique_snippet(proj_text)
    for ev in extracted_resume.skill_evidence:
        ev_type = (ev.evidence_type or "").lower()
        sec_low = (ev.section or "").lower()
        if ev_type in ("project", "demonstrated", "work experience", "contextual") or any(
            k in sec_low for k in ("project", "experience", "intern", "achiev")
        ):
            _add_unique_snippet(f"{ev.original_skill_name} {ev.evidence}".strip())

    if not cand_snippets:
        return 0.0, []

    cand_tokens = _tokenize_keywords(" ".join(cand_snippets))
    # Include light-stemmed & normalized variants of demonstrated skills/snippets for robust overlap
    cand_norm_tokens = set(cand_tokens) | _dynamic_concept_tokens(" ".join(cand_snippets))
    # Map compact known skill names found as close variations (e.g. MachineLearing -> machine, learning)
    for raw_tok in list(cand_tokens):
        if len(raw_tok) >= 8:
            for canon in _known_canonical_skill_set():
                if len(canon) >= 8:
                    sim, _ = _compute_fuzzy_pair_metrics(raw_tok, _compact_skill_key(canon))
                    if sim >= 0.85:
                        cand_norm_tokens.update(_tokenize_keywords(canon))

    matched_evidence: list[str] = []
    matched_count = 0

    for jd_resp in jd_items:
        resp_tokens = _tokenize_keywords(jd_resp)
        if not resp_tokens:
            continue
        resp_stems = resp_tokens | _dynamic_concept_tokens(jd_resp)
        overlap_ratio = len(resp_stems & cand_norm_tokens) / max(len(resp_tokens), 1)
        if overlap_ratio >= 0.2:
            matched_count += 1
            matched_evidence.append(jd_resp)

    ratio = matched_count / len(jd_items)
    has_project_evidence = bool(extracted_resume.projects) or any(
        "project" in (ev.section or "").lower() or (ev.evidence_type or "").lower() == "project"
        for ev in extracted_resume.skill_evidence
    )
    if matched_count > 0 and has_project_evidence:
        ratio = min(1.0, ratio + 0.15)
    return min(1.0, max(0.0, ratio)), matched_evidence


def evaluate_certifications_and_additional(
    approved_jd: JobDescription, extracted_resume: ExtractedResume
) -> tuple[float, str]:
    """Evaluate certifications, achievements, and preferred/additional JD signals."""
    interpreted = interpret_jd_requirements(approved_jd)
    jd_cert_reqs = deduplicate_skills(interpreted.certifications)
    cand_certs = deduplicate_skills(extracted_resume.certifications)
    cand_achievements = deduplicate_skills(extracted_resume.achievements)
    cand_blob = " ".join(cand_certs + cand_achievements + extracted_resume.internships).lower()

    if jd_cert_reqs:
        matched_certs = [
            c
            for c in jd_cert_reqs
            if _phrase_in_text_boundary(_normalize_spaced_key(c), cand_blob)
            or _phrase_in_text_boundary(normalize_skill_token(c), cand_blob)
        ]
        ratio = len(matched_certs) / len(jd_cert_reqs)
        if not matched_certs and cand_certs:
            ratio = 0.25
        summary = (
            f"Matched {len(matched_certs)}/{len(jd_cert_reqs)} requested certifications/standards"
            + (f" ({', '.join(matched_certs)})" if matched_certs else "")
            + "."
        )
        return min(1.0, max(0.0, ratio)), summary

    if cand_certs or cand_achievements:
        return (
            1.0,
            f"No mandatory certifications required; candidate brings {len(cand_certs)} certification(s) and {len(cand_achievements)} achievement(s).",
        )
    return (
        0.70,
        "No specific certifications requested in JD; neutral baseline applied without penalty.",
    )


def determine_ai_recommendation(
    score: float,
    *,
    strong_min: float = 80.0,
    good_min: float = 65.0,
    moderate_min: float = 45.0,
    low_label: AIRecommendation = "Lower Match",
) -> AIRecommendation:
    """Map numeric match score to a configurable advisory AI recommendation (never auto-rejects)."""
    if score >= strong_min:
        return "Strong Match"
    if score >= good_min:
        return "Good Match"
    if score >= moderate_min:
        return "Moderate Match"
    return low_label


def _safe_ratio(value: float) -> float:
    """Guard against NaN/Inf and clamp normalized component ratios to [0.0, 1.0]."""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(numeric) or math.isinf(numeric):
        return 0.0
    return min(1.0, max(0.0, numeric))


_CATEGORY_INTERPRETATION_CACHE: dict[str, CategoryInterpretationSpec] = {}


def reset_category_interpretation_cache() -> None:
    """Clear in-memory Gemini category understanding cache."""
    _CATEGORY_INTERPRETATION_CACHE.clear()


def _extract_resume_evidence_corpus(extracted_resume: ExtractedResume) -> list[tuple[str, str]]:
    """Collect deduplicated (section, sentence) pairs across all extracted resume sections."""
    items: list[tuple[str, str]] = []
    seen: set[str] = set()

    def _add(sec: str, txt: str) -> None:
        cleaned = re.sub(r"\s+", " ", (txt or "").strip())
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            items.append((sec, cleaned))

    for work in extracted_resume.work_experience:
        hdr = f"{work.job_title or 'Role'} at {work.company_name or 'Company'}"
        work_techs = list(getattr(work, "technologies_used", None) or [])
        if work.job_title or work_techs:
            _add("Work Experience", f"{hdr} ({', '.join(work_techs)})".strip())
        for resp in work.responsibilities:
            _add("Work Experience", f"{hdr}: {resp}")
    for proj in extracted_resume.projects:
        txt = " — ".join(
            p for p in (proj.project_name, proj.description, proj.candidate_contribution, ", ".join(proj.technologies_used)) if p
        )
        _add("Projects", txt)
    for ev in extracted_resume.skill_evidence:
        _add(ev.section or "Skills", f"{ev.original_skill_name}: {ev.evidence}")
    for s in extracted_resume.soft_skills:
        _add("Soft Skills", s)
    for a in extracted_resume.achievements:
        _add("Achievements", a)
    for c in extracted_resume.certifications:
        _add("Certifications", c)
    for i in extracted_resume.internships:
        _add("Internships", i)
    for edu in extracted_resume.education:
        _add("Education", " ".join(p for p in (edu.degree, edu.specialization, edu.institution) if p))
    return items


def _infer_category_strategy_locally(
    category_name: str,
    approved_jd: JobDescription | None = None,
) -> CategoryInterpretationSpec | None:
    """Resolve clear HR scoring category meanings locally without restricting valid custom names."""
    from schemas.matching_schema import normalize_category_name_key

    cleaned = " ".join(category_name.strip().split())
    norm_name = normalize_category_name_key(cleaned)
    low = re.sub(r"[^a-z0-9+#.\s-]+", " ", cleaned.lower()).strip()

    def _jd_list_or(fallback: list[str], preferred: list[str] | None = None) -> list[str]:
        vals = [x for x in (preferred or []) if x]
        return vals[:6] if vals else fallback

    if re.search(r"\bats\b", low) or any(
        k in low for k in ("applicant tracking", "resume readability", "resume structure", "resume completeness", "keyword coverage")
    ):
        return CategoryInterpretationSpec(
            category_name=cleaned,
            normalized_name=norm_name,
            competency_meaning="Evaluate resume parsing integrity, structured section completeness, JD keyword/requirement coverage, and semantic terminology alignment.",
            relevant_jd_requirements=list((approved_jd.mandatory_skills or approved_jd.technical_skills)[:8]) if approved_jd else ["JD core skills & requirements"],
            resume_evidence_signals=["Extraction quality & char/page integrity", "Contact/Skills/Experience/Projects/Education completeness", "Matched JD terms"],
            evaluation_strategy="ats_score",
            interpretation_source="python_semantic",
        )
    if any(k in low for k in ("mandatory skill", "must have", "must-have", "required core")):
        return CategoryInterpretationSpec(
            category_name=cleaned,
            normalized_name=norm_name,
            competency_meaning="Coverage and evidence depth of mandatory JD skills.",
            relevant_jd_requirements=list(approved_jd.mandatory_skills[:8]) if approved_jd else [],
            resume_evidence_signals=["Skill evidence", "Work & project usage"],
            evaluation_strategy="mandatory_skills",
        )
    if any(k in low for k in ("preferred skill", "nice to have", "nice-to-have", "desirable skill", "bonus skill")):
        return CategoryInterpretationSpec(
            category_name=cleaned,
            normalized_name=norm_name,
            competency_meaning="Coverage of preferred or bonus JD skills.",
            relevant_jd_requirements=list(approved_jd.preferred_skills[:8]) if approved_jd else [],
            resume_evidence_signals=["Listed & applied preferred tools"],
            evaluation_strategy="preferred_skills",
        )
    if any(k in low for k in ("relevant exp", "role exp", "domain exp")):
        return CategoryInterpretationSpec(
            category_name=cleaned,
            normalized_name=norm_name,
            competency_meaning="Relevant years of role-aligned experience.",
            relevant_jd_requirements=[approved_jd.relevant_experience] if approved_jd and approved_jd.relevant_experience else [],
            resume_evidence_signals=["Work experience durations & aligned duties"],
            evaluation_strategy="relevant_experience",
        )
    if any(k in low for k in ("total exp", "overall exp", "overall tenure")):
        return CategoryInterpretationSpec(
            category_name=cleaned,
            normalized_name=norm_name,
            competency_meaning="Total cumulative professional work experience.",
            relevant_jd_requirements=[approved_jd.total_experience] if approved_jd and approved_jd.total_experience else [],
            resume_evidence_signals=["Total employment timeline"],
            evaluation_strategy="total_experience",
        )
    if any(k in low for k in ("project management", "program management", "delivery management", "agile management")):
        return CategoryInterpretationSpec(
            category_name=cleaned,
            normalized_name=norm_name,
            competency_meaning="Planning, scheduling, stakeholder coordination, delivery ownership, and milestone execution.",
            relevant_jd_requirements=list(approved_jd.responsibilities[:5]) if approved_jd else ["Project delivery & coordination"],
            resume_evidence_signals=["Agile/Scrum", "Timeline/milestone delivery", "Project ownership"],
            evaluation_strategy="project_management",
        )
    if any(k in low for k in ("research", "publication", "thesis", "r&d", "scientific")):
        return CategoryInterpretationSpec(
            category_name=cleaned,
            normalized_name=norm_name,
            competency_meaning="Research depth, experimentation, publications, thesis, or R&D prototyping.",
            relevant_jd_requirements=[approved_jd.job_title] if approved_jd else ["Research & experimentation"],
            resume_evidence_signals=["Publications", "Experiments", "Thesis", "Prototypes", "Advanced degrees"],
            evaluation_strategy="research_experience",
        )
    if any(k in low for k in ("problem solving", "problem-solving", "analytical", "critical thinking", "troubleshooting", "debugging")):
        return CategoryInterpretationSpec(
            category_name=cleaned,
            normalized_name=norm_name,
            competency_meaning="Analytical reasoning, debugging, optimization, root-cause analysis, and technical problem resolution.",
            relevant_jd_requirements=list(approved_jd.responsibilities[:5]) if approved_jd else ["Complex technical problem solving"],
            resume_evidence_signals=["Optimization metrics", "Root cause fixes", "Algorithm design", "System troubleshooting"],
            evaluation_strategy="problem_solving",
        )
    if any(k in low for k in ("leadership", "mentoring", "people management", "team lead", "ownership")):
        return CategoryInterpretationSpec(
            category_name=cleaned,
            normalized_name=norm_name,
            competency_meaning="Team management, mentoring, technical ownership, decision-making, and leading initiatives.",
            relevant_jd_requirements=list(approved_jd.responsibilities[:5]) if approved_jd else ["Leadership & ownership"],
            resume_evidence_signals=["Led team", "Mentored peers", "Architected/owned system", "Cross-functional leadership"],
            evaluation_strategy="soft_leadership",
        )
    if any(k in low for k in ("communication", "presentation", "documentation", "stakeholder", "teamwork", "collaboration", "interpersonal", "soft skill")):
        return CategoryInterpretationSpec(
            category_name=cleaned,
            normalized_name=norm_name,
            competency_meaning="Written/verbal communication, client/stakeholder interaction, documentation, and teamwork.",
            relevant_jd_requirements=list(approved_jd.responsibilities[:5]) if approved_jd else ["Stakeholder collaboration & documentation"],
            resume_evidence_signals=["Client meetings", "Presentations", "Technical docs", "Cross-team collaboration"],
            evaluation_strategy="soft_communication",
        )
    if any(k in low for k in ("domain knowledge", "industry knowledge", "subject matter", "business domain", "ai knowledge", "ml knowledge", "machine learning knowledge")):
        return CategoryInterpretationSpec(
            category_name=cleaned,
            normalized_name=norm_name,
            competency_meaning=f"Practical and conceptual understanding of the {approved_jd.job_title if approved_jd else 'target role'} domain and core workflows.",
            relevant_jd_requirements=list((approved_jd.technical_skills + approved_jd.responsibilities)[:6]) if approved_jd else [],
            resume_evidence_signals=["Domain skills", "Work duties", "Taxonomy subskills", "Relevant projects"],
            evaluation_strategy="domain_knowledge",
        )
    if any(k in low for k in ("technical", "skill", "tech stack", "coding", "programming", "tooling", "framework", "competenc", "technology", "stack")):
        return CategoryInterpretationSpec(
            category_name=cleaned,
            normalized_name=norm_name,
            competency_meaning="Technical skill coverage, parent/subskill hierarchy, and practical tool/framework proof.",
            relevant_jd_requirements=_jd_list_or(["Technical skills"], approved_jd.technical_skills if approved_jd else None),
            resume_evidence_signals=["Exact/Normalized/Alias/Subskill/Contextual skill matches"],
            evaluation_strategy="skills_coverage",
        )
    if any(k in low for k in ("experience", "tenure", "career", "work history", "seniority", "background", "industry exp")):
        return CategoryInterpretationSpec(
            category_name=cleaned,
            normalized_name=norm_name,
            competency_meaning="Meaning-aligned work experience tenure and role responsibilities.",
            relevant_jd_requirements=[approved_jd.experience] if approved_jd and approved_jd.experience else [],
            resume_evidence_signals=["Work durations", "Role responsibilities", "Technologies used"],
            evaluation_strategy="experience_depth",
        )
    if any(k in low for k in ("education", "degree", "qualification", "academic", "university", "cgpa", "gpa", "diploma")):
        return CategoryInterpretationSpec(
            category_name=cleaned,
            normalized_name=norm_name,
            competency_meaning="Academic degree level and relevant field of study.",
            relevant_jd_requirements=list(approved_jd.qualifications[:5]) if approved_jd else [],
            resume_evidence_signals=["Degree & specialization entries"],
            evaluation_strategy="education_credentials",
        )
    if any(k in low for k in ("semantic", "context", "relevance", "overall fit", "role fit", "alignment", "embedding", "similarity", "profile match")):
        return CategoryInterpretationSpec(
            category_name=cleaned,
            normalized_name=norm_name,
            competency_meaning="Overall semantic and contextual alignment between candidate profile and JD.",
            relevant_jd_requirements=[approved_jd.job_overview or approved_jd.job_title] if approved_jd else [],
            resume_evidence_signals=["Dense vector embeddings / lexical contextual overlap"],
            evaluation_strategy="semantic_alignment",
        )
    if any(k in low for k in ("project", "responsibilit", "hands on", "hands-on", "practical", "portfolio", "deliverable", "duties", "execution")):
        return CategoryInterpretationSpec(
            category_name=cleaned,
            normalized_name=norm_name,
            competency_meaning="Practical project execution and alignment with key JD responsibilities.",
            relevant_jd_requirements=list(approved_jd.responsibilities[:6]) if approved_jd else [],
            resume_evidence_signals=["Project descriptions", "Work responsibilities", "Technologies deployed"],
            evaluation_strategy="projects_execution",
        )
    if any(k in low for k in ("intern", "trainee", "apprentice")):
        return CategoryInterpretationSpec(
            category_name=cleaned,
            normalized_name=norm_name,
            competency_meaning="Internship, co-op, or trainee experience.",
            relevant_jd_requirements=["Practical internship or industry training"],
            resume_evidence_signals=["Internship entries"],
            evaluation_strategy="internships",
        )
    if any(k in low for k in ("certif", "license", "standard", "compliance", "hse", "iso", "achievement", "award", "course", "training", "additional")):
        return CategoryInterpretationSpec(
            category_name=cleaned,
            normalized_name=norm_name,
            competency_meaning="Certifications, compliance standards, awards, and formal courses.",
            relevant_jd_requirements=list(approved_jd.qualifications[:4]) if approved_jd else [],
            resume_evidence_signals=["Certifications & achievements"],
            evaluation_strategy="certifications_compliance",
        )

    # Taxonomy or direct JD-domain terms (e.g., "Machine Learning", "Python Programming", "AI", "Cloud Architecture")
    norm_tok = normalize_skill_token(cleaned)
    tokens = [
        t for t in re.findall(r"[a-z0-9+#.-]{2,}", low)
        if t not in {"and", "the", "for", "with", "category", "score", "knowledge", "experience", "skills"}
    ]
    if norm_tok in SKILL_TAXONOMY or norm_tok in _SKILL_ALIASES or any(
        normalize_skill_token(t) in SKILL_TAXONOMY for t in tokens
    ):
        return CategoryInterpretationSpec(
            category_name=cleaned,
            normalized_name=norm_name,
            competency_meaning=f"Candidate mastery and practical evidence in '{cleaned}'.",
            relevant_jd_requirements=[cleaned],
            resume_evidence_signals=[f"Skills, work duties, and projects involving {cleaned}"],
            evaluation_strategy="domain_knowledge",
        )

    if approved_jd is not None:
        jd_skill_blob = " ".join(
            [
                approved_jd.job_title,
                " ".join(approved_jd.technical_skills),
                " ".join(approved_jd.mandatory_skills),
                " ".join(approved_jd.preferred_skills),
            ]
        ).lower()
        jd_blob = " ".join(
            [
                jd_skill_blob,
                approved_jd.job_overview or "",
                approved_jd.job_summary or "",
                " ".join(approved_jd.responsibilities),
                " ".join(approved_jd.qualifications),
            ]
        ).lower()
        full_tok_phrase = " ".join(tokens).strip()
        matched_jd_skill = (
            (norm_tok and _phrase_in_text_boundary(norm_tok, jd_blob))
            or (full_tok_phrase and _phrase_in_text_boundary(full_tok_phrase, jd_blob))
            or (len(tokens) == 1 and len(tokens[0]) >= 3 and _phrase_in_text_boundary(tokens[0], jd_skill_blob))
        )
        if matched_jd_skill:
            return CategoryInterpretationSpec(
                category_name=cleaned,
                normalized_name=norm_name,
                competency_meaning=f"JD-aligned competency evaluation for '{cleaned}'.",
                relevant_jd_requirements=[cleaned],
                resume_evidence_signals=[f"Direct/contextual proof of {cleaned}"],
                evaluation_strategy="domain_knowledge",
            )
    return None


def _is_obviously_cryptic_or_nonsense(category_name: str) -> bool:
    """Detect non-competency gibberish or ambiguous placeholders when Gemini cannot clarify."""
    low = category_name.strip().lower()
    if any(
        bad in low
        for bad in (
            "zodiac",
            "astrology",
            "horoscope",
            "favorite color",
            "favourite color",
            "lucky number",
            "tbd",
            "unknown",
            "asdf",
            "qwerty",
            "xyz",
        )
    ):
        return True
    words = re.findall(r"[a-z]{2,}", low)
    if not words:
        return True
    # Single word with no vowels (consonant soup like "xkcd", "mnopq")
    if len(words) == 1 and not re.search(r"[aeiouy]", words[0]):
        return True
    # Multiple nonsense tokens without common English vowels/length
    if all(len(w) >= 7 and sum(1 for c in w if c in "aeiouy") <= 1 for w in words):
        return True
    return False


def interpret_scoring_categories(
    weights: ScoringWeights,
    approved_jd: JobDescription,
    *,
    use_gemini: bool = True,
) -> list[CategoryInterpretationSpec]:
    """Understand every worker-configured scoring category via Python semantics + cached Gemini."""
    from schemas.matching_schema import normalize_category_name_key
    from services.jd_generation.jd_generator import DEFAULT_GEMINI_MODEL, call_gemini_structured

    if not weights.categories:
        raise ValueError(
            "Scoring configuration must define at least 5 explicit categories summing to 100%."
        )

    model_version = (os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    jd_sig = hashlib.sha256(
        f"{approved_jd.job_title}|{'|'.join(approved_jd.technical_skills)}".encode("utf-8")
    ).hexdigest()[:12]

    specs_by_idx: dict[int, CategoryInterpretationSpec] = {}
    unfamiliar_names: list[str] = []
    unfamiliar_indices: list[int] = []

    for idx, cat in enumerate(weights.categories):
        local = _infer_category_strategy_locally(cat.category_name, approved_jd)
        if local is not None:
            specs_by_idx[idx] = local
            continue

        norm_key = normalize_category_name_key(cat.category_name)
        cache_key = f"{model_version}:{jd_sig}:{norm_key}"
        if cache_key in _CATEGORY_INTERPRETATION_CACHE:
            cached = _CATEGORY_INTERPRETATION_CACHE[cache_key]
            specs_by_idx[idx] = cached.model_copy(update={"category_name": cat.category_name})
        else:
            unfamiliar_names.append(cat.category_name)
            unfamiliar_indices.append(idx)

    if unfamiliar_names and use_gemini:
        try:
            from prompts.candidate_evaluation_prompt import build_category_interpretation_prompt

            prompt = build_category_interpretation_prompt(unfamiliar_names, approved_jd)
            raw = call_gemini_structured(
                prompt=prompt,
                response_schema=GeminiCategoryInterpretationList,
                temperature=0.1,
            )
            parsed = GeminiCategoryInterpretationList.model_validate(raw)
            by_norm = {
                normalize_category_name_key(item.category_name): item
                for item in parsed.interpretations
            }
            for idx, cname in zip(unfamiliar_indices, unfamiliar_names):
                nk = normalize_category_name_key(cname)
                item = by_norm.get(nk)
                if item is not None:
                    spec = item.model_copy(
                        update={
                            "category_name": cname,
                            "normalized_name": nk,
                            "interpretation_source": "gemini_interpreted",
                        }
                    )
                    specs_by_idx[idx] = spec
                    _CATEGORY_INTERPRETATION_CACHE[f"{model_version}:{jd_sig}:{nk}"] = spec
        except Exception:
            pass

    # Fallback resolution for any remaining unfamiliar categories without Gemini
    final_specs: list[CategoryInterpretationSpec] = []
    ambiguous_msgs: list[str] = []
    for idx, cat in enumerate(weights.categories):
        spec = specs_by_idx.get(idx)
        if spec is None:
            nk = normalize_category_name_key(cat.category_name)
            if _is_obviously_cryptic_or_nonsense(cat.category_name):
                spec = CategoryInterpretationSpec(
                    category_name=cat.category_name,
                    normalized_name=nk,
                    competency_meaning="Ambiguous or unrecognized evaluation metric.",
                    evaluation_strategy="ambiguous",
                    is_ambiguous=True,
                    clarification_question=f"Please clarify what '{cat.category_name}' evaluates or map it to a recruitment competency before scoring.",
                    interpretation_source="jd_fallback",
                )
            else:
                spec = CategoryInterpretationSpec(
                    category_name=cat.category_name,
                    normalized_name=nk,
                    competency_meaning=f"Custom recruitment criterion '{cat.category_name}' evaluated against {approved_jd.job_title} JD & resume evidence.",
                    relevant_jd_requirements=list((approved_jd.technical_skills + approved_jd.responsibilities)[:5]),
                    resume_evidence_signals=[
                        f"Work responsibilities, projects, achievements, and skills demonstrating '{cat.category_name}'."
                    ],
                    evaluation_strategy="custom_hybrid_evidence",
                    is_ambiguous=False,
                    interpretation_source="jd_fallback",
                )
        if spec.is_ambiguous or spec.evaluation_strategy == "ambiguous":
            ambiguous_msgs.append(
                spec.clarification_question
                or f"Category '{cat.category_name}' is ambiguous; please clarify what competency it should evaluate."
            )
        final_specs.append(spec)

    if ambiguous_msgs:
        raise ValueError("; ".join(ambiguous_msgs))
    return final_specs


def validate_scoring_categories_for_jd(
    weights: ScoringWeights,
    approved_jd: JobDescription,
) -> list[tuple[DynamicScoringCategory, str, str]]:
    """Interpret & validate worker-configured scoring categories cleanly (no fixed name rejections)."""
    specs = interpret_scoring_categories(weights, approved_jd, use_gemini=True)
    return [
        (cat, spec.evaluation_strategy, spec.competency_meaning or spec.evaluation_strategy)
        for cat, spec in zip(weights.categories, specs)
    ]


def _evaluate_ats_score(
    approved_jd: JobDescription,
    extracted_resume: ExtractedResume,
    skill_details: SkillMatchingDetails,
    skill_ratio: float,
    exp_ratio: float,
    edu_ratio: float,
    sem_ratio: float,
) -> tuple[float, list[str], list[str], list[str], str, str]:
    """Comprehensive ATS Score: parsing readability (25%) + structure (25%) + JD coverage (35%) + terminology/semantic (15%)."""
    eq = extracted_resume.extraction_quality
    readability_base = {"good": 1.0, "partial": 0.72, "scanned_fallback": 0.55, "insufficient": 0.20}.get(
        eq.extraction_status, 0.70
    )
    if eq.char_count < 150 and eq.extraction_status == "good":
        readability_base = min(readability_base, 0.55)
    if eq.prompt_injection_detected:
        readability_base = max(0.30, readability_base - 0.15)

    sections_present = {
        "Contact Info": bool(extracted_resume.email or extracted_resume.phone),
        "Skills": bool(extracted_resume.technical_skills or extracted_resume.skill_evidence),
        "Work Experience": bool(extracted_resume.work_experience or extracted_resume.total_experience is not None),
        "Projects": bool(extracted_resume.projects),
        "Education": bool(extracted_resume.education),
    }
    present_names = [k for k, v in sections_present.items() if v]
    missing_sections = [k for k, v in sections_present.items() if not v]
    structure_ratio = len(present_names) / 5.0

    jd_cov_ratio = min(1.0, max(0.0, 0.65 * _safe_ratio(skill_ratio) + 0.25 * _safe_ratio(exp_ratio) + 0.10 * _safe_ratio(edu_ratio)))
    term_ratio = min(1.0, max(0.0, 0.50 * _safe_ratio(skill_details.skill_coverage_ratio) + 0.50 * _safe_ratio(sem_ratio)))

    final_ratio = min(
        1.0,
        max(0.0, 0.25 * readability_base + 0.25 * structure_ratio + 0.35 * jd_cov_ratio + 0.15 * term_ratio),
    )

    matching_ev = [
        f"Parsing status '{eq.extraction_status}' ({eq.char_count} chars, confidence {eq.confidence_score})",
        f"Sections detected ({len(present_names)}/5): {', '.join(present_names) or 'None'}",
        f"JD skill coverage: {round(skill_details.skill_coverage_ratio * 100, 1)}% ({len(skill_details.matched_skills)}/{max(len(skill_details.jd_required_skills), 1)} matched)",
    ]
    missing_weak: list[str] = []
    if missing_sections:
        missing_weak.append(f"Missing ATS sections: {', '.join(missing_sections)}")
    if skill_details.missing_skills:
        missing_weak.append(f"Unmatched JD terms: {', '.join(skill_details.missing_skills[:5])}")

    req_list = list((approved_jd.mandatory_skills or approved_jd.technical_skills)[:6])
    explanation = (
        f"ATS Score {round(final_ratio * 100, 1)}%: Readability={round(readability_base * 100)}%, "
        f"Sections={len(present_names)}/5, JD Coverage={round(jd_cov_ratio * 100)}%, "
        f"Terminology/Semantic={round(term_ratio * 100)}%."
    )
    conf = "High" if eq.extraction_status == "good" and not eq.is_empty_extraction else ("Low" if eq.is_empty_extraction else "Medium")
    return round(final_ratio, 4), matching_ev, req_list, missing_weak, explanation, conf


def _evaluate_cue_category(
    category_name: str,
    cues: tuple[str, ...],
    approved_jd: JobDescription,
    extracted_resume: ExtractedResume,
    *,
    baseline_when_empty_jd: float = 0.0,
) -> tuple[float, list[str], list[str], list[str], str, str]:
    """Evidence-first evaluator matching intent-specific cues across resume sections without guessing."""
    corpus = _extract_resume_evidence_corpus(extracted_resume)
    ev_hits: list[str] = []
    matched_cues: set[str] = set()
    for sec, sentence in corpus:
        low_s = sentence.lower()
        row_cues = [c for c in cues if _phrase_in_text_boundary(c, low_s) or (len(c) >= 6 and c in low_s)]
        if row_cues:
            matched_cues.update(row_cues)
            ev_hits.append(f"[{sec}] {sentence[:180]}")

    jd_blob = " ".join(
        [approved_jd.job_title, approved_jd.job_overview or "", approved_jd.job_summary or ""]
        + list(approved_jd.responsibilities)
    ).lower()
    jd_reqs = [c.title() for c in cues if c in jd_blob][:6] or [f"{category_name} aligned with {approved_jd.job_title}"]

    if not ev_hits:
        return (
            baseline_when_empty_jd,
            [],
            jd_reqs,
            [f"No explicit resume evidence found for {category_name}."],
            f"Insufficient resume evidence supporting '{category_name}'.",
            "Low",
        )

    distinct_hits = len(matched_cues)
    work_or_proj_bonus = 0.12 if any(ev.startswith(("[Work Experience]", "[Projects]", "[Achievements]")) for ev in ev_hits) else 0.0
    raw = min(1.0, 0.35 + (0.14 * distinct_hits) + work_or_proj_bonus)
    conf = "High" if distinct_hits >= 3 and work_or_proj_bonus > 0 else "Medium"
    missing_weak = [] if distinct_hits >= 3 else [f"Limited breadth of documented {category_name.lower()} examples (found {distinct_hits} signal(s))."]
    explanation = f"Found {len(ev_hits)} evidence item(s) across resume demonstrating {', '.join(sorted(matched_cues)[:5])}."
    return round(raw, 4), ev_hits[:6], jd_reqs, missing_weak, explanation, conf


def _evaluate_domain_knowledge_criterion(
    category_name: str,
    approved_jd: JobDescription,
    extracted_resume: ExtractedResume,
    skill_details: SkillMatchingDetails,
    skill_ratio: float,
    proj_ratio: float,
) -> tuple[float, list[str], list[str], list[str], str, str]:
    """Evaluate domain knowledge or a specific technical subject category cleanly."""
    low = category_name.lower()
    if any(k in low for k in ("domain knowledge", "industry knowledge", "subject matter", "business domain")):
        ratio = min(1.0, max(0.0, 0.65 * _safe_ratio(skill_ratio) + 0.35 * _safe_ratio(proj_ratio)))
        ev = [f"{m.jd_skill} via {m.resume_skill} ({m.section})" for m in skill_details.matched_skills[:6]]
        missing = list(skill_details.missing_skills[:5])
        reqs = list((approved_jd.mandatory_skills or approved_jd.technical_skills)[:6])
        conf = "High" if len(ev) >= 3 else ("Medium" if ev else "Low")
        return (
            round(ratio, 4),
            ev,
            reqs,
            missing,
            f"Domain alignment based on {len(ev)} matched JD skill(s) and {round(proj_ratio * 100)}% responsibility overlap.",
            conf,
        )

    tokens = [
        t for t in re.findall(r"[a-z0-9+#.-]{2,}", low)
        if t not in {"and", "or", "for", "with", "the", "skills", "knowledge", "domain"}
    ]
    norm_phrase = normalize_skill_token(category_name)
    corpus = _extract_resume_evidence_corpus(extracted_resume)
    matched_skills_subset = [
        m for m in skill_details.matched_skills
        if norm_phrase in normalize_skill_token(m.jd_skill)
        or normalize_skill_token(m.jd_skill) in norm_phrase
        or any(tok in m.jd_skill.lower() for tok in tokens)
    ]
    ev_list = [f"{m.jd_skill} -> {m.resume_skill} ({m.section})" for m in matched_skills_subset]

    if matched_skills_subset:
        avg_s = sum(m.requirement_score / 100.0 for m in matched_skills_subset) / len(matched_skills_subset)
        return (
            round(min(1.0, avg_s), 4),
            ev_list[:6],
            [category_name],
            [],
            f"Evaluated directly against JD-matched skills relevant to '{category_name}'.",
            "High" if len(ev_list) >= 2 else "Medium",
        )

    node = SKILL_TAXONOMY.get(norm_phrase)
    hits: list[str] = []
    for sec, sent in corpus:
        sl = sent.lower()
        if (norm_phrase and _phrase_in_text_boundary(norm_phrase, sl)) or any(
            _phrase_in_text_boundary(t, sl) for t in tokens
        ):
            hits.append(f"[{sec}] {sent[:160]}")
        elif node is not None:
            sub_match = [s for s in (node.subskills + node.tools) if _phrase_in_text_boundary(s.lower(), sl)]
            if sub_match:
                hits.append(f"[{sec}] {', '.join(sub_match[:3])}: {sent[:120]}")

    if hits:
        ratio = min(1.0, 0.45 + 0.15 * len(hits))
        return round(ratio, 4), hits[:6], [category_name], [], f"Found {len(hits)} evidence item(s) for '{category_name}'.", "Medium"

    return (
        0.0,
        [],
        [category_name],
        [f"No resume evidence found for '{category_name}'."],
        f"No supporting evidence identified for '{category_name}'.",
        "Low",
    )


def _evaluate_custom_hybrid_fallback(
    spec: CategoryInterpretationSpec,
    approved_jd: JobDescription,
    extracted_resume: ExtractedResume,
    skill_details: SkillMatchingDetails,
) -> tuple[float, list[str], list[str], list[str], str, str]:
    """Deterministic Python evidence evaluator when custom categories run without Gemini or fail API."""
    query_terms = [
        t for t in re.findall(r"[a-z0-9+#.-]{3,}", (spec.category_name + " " + " ".join(spec.resume_evidence_signals)).lower())
        if t not in _STOPWORDS and t not in {"custom", "category", "criterion", "evidence", "resume", "evaluated", "work", "skills"}
    ]
    corpus = _extract_resume_evidence_corpus(extracted_resume)
    hits: list[str] = []
    matched_terms: set[str] = set()
    for sec, sent in corpus:
        sl = sent.lower()
        row_t = [t for t in set(query_terms) if _phrase_in_text_boundary(t, sl)]
        if row_t:
            matched_terms.update(row_t)
            hits.append(f"[{sec}] {sent[:160]}")

    if not hits:
        return (
            0.0,
            [],
            spec.relevant_jd_requirements or [spec.category_name],
            [f"No explicit evidence found for '{spec.category_name}' in extracted resume."],
            f"No verifiable resume evidence found for '{spec.category_name}'.",
            "Low",
        )

    ratio = min(0.85, 0.30 + 0.12 * len(matched_terms) + (0.10 if len(hits) >= 2 else 0.0))
    return (
        round(ratio, 4),
        hits[:6],
        spec.relevant_jd_requirements or [spec.category_name],
        [] if len(hits) >= 3 else [f"Partial evidence only for '{spec.category_name}'."],
        f"Hybrid Python evidence matched {len(matched_terms)} relevant concept(s) across {len(hits)} resume item(s).",
        "Medium" if len(hits) >= 2 else "Low",
    )


def _evaluate_custom_categories_hybrid_batch(
    custom_specs: list[CategoryInterpretationSpec],
    approved_jd: JobDescription,
    extracted_resume: ExtractedResume,
    skill_details: SkillMatchingDetails,
) -> dict[str, tuple[float, list[str], list[str], list[str], str, str]]:
    """Evaluate custom categories using Gemini (when available) with strict Python evidence validation."""
    results: dict[str, tuple[float, list[str], list[str], list[str], str, str]] = {}
    if not custom_specs:
        return results

    corpus = _extract_resume_evidence_corpus(extracted_resume)
    has_any_resume_data = bool(
        corpus or extracted_resume.technical_skills or extracted_resume.work_experience or extracted_resume.projects
    )
    if not has_any_resume_data:
        for sp in custom_specs:
            results[sp.category_name] = (
                0.0,
                [],
                sp.relevant_jd_requirements or [sp.category_name],
                ["Resume contains no extractable evidence."],
                f"Cannot award points for '{sp.category_name}' because resume extraction is empty.",
                "Low",
            )
        return results

    try:
        from prompts.candidate_evaluation_prompt import build_custom_category_evaluation_prompt
        from services.jd_generation.jd_generator import call_gemini_structured

        prompt = build_custom_category_evaluation_prompt(custom_specs, approved_jd, extracted_resume)
        raw = call_gemini_structured(
            prompt=prompt,
            response_schema=GeminiCustomCategoryEvalBatch,
            temperature=0.1,
        )
        parsed = GeminiCustomCategoryEvalBatch.model_validate(raw)
        by_name = {ev.category_name.strip().lower(): ev for ev in parsed.evaluations}
        for sp in custom_specs:
            ev = by_name.get(sp.category_name.strip().lower())
            if ev is not None:
                # Guardrail: cap Gemini score if it gave >=80 without citing at least 1 concrete evidence snippet
                capped_pct = float(ev.obtained_percentage)
                if not ev.matching_evidence:
                    capped_pct = min(capped_pct, 35.0)
                results[sp.category_name] = (
                    round(min(1.0, max(0.0, capped_pct / 100.0)), 4),
                    list(ev.matching_evidence[:6]),
                    list(ev.relevant_jd_requirements[:6] or sp.relevant_jd_requirements),
                    list(ev.missing_or_weak_evidence[:6]),
                    ev.explanation or f"Hybrid Gemini+Evidence evaluation for '{sp.category_name}'.",
                    ev.confidence_level,
                )
    except Exception:
        pass

    for sp in custom_specs:
        if sp.category_name not in results:
            results[sp.category_name] = _evaluate_custom_hybrid_fallback(
                sp, approved_jd, extracted_resume, skill_details
            )
    return results


def calculate_dynamic_component_scores(
    *,
    weights: ScoringWeights,
    approved_jd: JobDescription,
    extracted_resume: ExtractedResume,
    skill_details: SkillMatchingDetails,
    skill_ratio: float,
    exp_ratio: float,
    exp_details: ExperienceEvaluationDetails,
    edu_ratio: float,
    edu_summary: str,
    sem_ratio: float,
    sem_method: str,
    proj_ratio: float,
    proj_matches: list[str],
    cert_ratio: float,
    cert_summary: str,
    notes: list[str],
) -> ComponentScoreBreakdown:
    """Compute candidate match score strictly from worker-configured dynamic categories & weights."""
    specs = interpret_scoring_categories(weights, approved_jd, use_gemini=True)

    mand_items = [m for m in skill_details.requirement_evaluations if m.is_mandatory]
    mand_ratio = (
        sum(m.requirement_score / 100.0 for m in mand_items) / len(mand_items)
        if mand_items
        else skill_ratio
    )
    pref_items = [m for m in skill_details.requirement_evaluations if not m.is_mandatory]
    pref_ratio = (
        sum(m.requirement_score / 100.0 for m in pref_items) / len(pref_items)
        if pref_items
        else skill_ratio
    )

    rel_years = exp_details.identified_relevant_experience_years
    tot_years = exp_details.identified_total_experience_years
    req_rel_min, _ = _parse_min_max_years(approved_jd.relevant_experience)
    req_tot_min, _ = _parse_min_max_years(approved_jd.total_experience)
    rel_exp_ratio = (
        exp_ratio
        if req_rel_min is None or req_rel_min <= 0 or rel_years is None
        else _score_single_experience_axis(rel_years, req_rel_min)
    )
    tot_exp_ratio = (
        exp_ratio
        if req_tot_min is None or req_tot_min <= 0 or tot_years is None
        else _score_single_experience_axis(tot_years, req_tot_min)
    )

    custom_specs = [sp for sp in specs if sp.evaluation_strategy == "custom_hybrid_evidence"]
    custom_eval_map = _evaluate_custom_categories_hybrid_batch(
        custom_specs, approved_jd, extracted_resume, skill_details
    )

    category_scores: list[DynamicCategoryScore] = []
    family_totals: dict[str, float] = {}
    formula_parts: list[str] = []

    for cat, spec in zip(weights.categories, specs):
        strat = spec.evaluation_strategy
        method_label = spec.competency_meaning or strat.replace("_", " ").title()
        match_ev: list[str] = []
        jd_reqs: list[str] = list(spec.relevant_jd_requirements)
        missing_weak: list[str] = []
        conf: str = "High"

        if strat == "ats_score":
            ratio, match_ev, jd_reqs, missing_weak, explanation, conf = _evaluate_ats_score(
                approved_jd, extracted_resume, skill_details, skill_ratio, exp_ratio, edu_ratio, sem_ratio
            )
            method_label = "ATS Readability, Section & JD Coverage Engine"
        elif strat == "skills_coverage":
            ratio = _safe_ratio(skill_ratio)
            match_ev = [f"{m.jd_skill} ({m.match_type}: {m.resume_skill} — {m.requirement_score}%)" for m in skill_details.matched_skills[:8]]
            missing_weak = list(skill_details.missing_skills[:6])
            jd_reqs = list(skill_details.jd_required_skills[:8])
            explanation = f"Skill coverage {round(ratio * 100.0, 1)}% across {len(skill_details.jd_required_skills)} JD requirement(s)."
            conf = "High" if skill_details.jd_required_skills else "Medium"
            method_label = "4-Level Universal Skill Matching Engine"
        elif strat == "mandatory_skills":
            ratio = _safe_ratio(mand_ratio)
            match_ev = [f"{m.jd_skill} ({m.resume_skill})" for m in mand_items if m.requirement_score > 0][:8]
            missing_weak = [m.jd_skill for m in mand_items if m.requirement_score == 0][:6]
            jd_reqs = [m.jd_skill for m in mand_items][:8]
            explanation = f"Mandatory skills coverage {round(ratio * 100.0, 1)}%."
            method_label = "Mandatory Skills Match Evaluator"
        elif strat == "preferred_skills":
            ratio = _safe_ratio(pref_ratio)
            match_ev = [f"{m.jd_skill} ({m.resume_skill})" for m in pref_items if m.requirement_score > 0][:8]
            missing_weak = [m.jd_skill for m in pref_items if m.requirement_score == 0][:6]
            jd_reqs = [m.jd_skill for m in pref_items][:8]
            explanation = f"Preferred skills coverage {round(ratio * 100.0, 1)}%."
            method_label = "Preferred Skills Match Evaluator"
        elif strat == "experience_depth":
            ratio = _safe_ratio(exp_ratio)
            match_ev = list(exp_details.supporting_evidence[:6])
            missing_weak = list(exp_details.uncertainty_notes[:4])
            jd_reqs = [exp_details.required_relevant_experience, exp_details.required_total_experience]
            explanation = exp_details.uncertainty_notes[0] if exp_details.uncertainty_notes else f"Meaning-aligned experience fit {round(ratio * 100.0, 1)}%."
            conf = "High" if exp_details.identified_total_experience_years is not None else "Low"
            method_label = "Meaning-Aligned Experience & Tenure Evaluator"
        elif strat == "relevant_experience":
            ratio = _safe_ratio(rel_exp_ratio)
            match_ev = list(exp_details.supporting_evidence[:5])
            explanation = f"Relevant experience {rel_years if rel_years is not None else 'N/A'} yrs vs JD {approved_jd.relevant_experience}."
            conf = "High" if rel_years is not None else "Low"
            method_label = "Relevant Experience Years Evaluator"
        elif strat == "total_experience":
            ratio = _safe_ratio(tot_exp_ratio)
            match_ev = list(exp_details.supporting_evidence[:5])
            explanation = f"Total experience {tot_years if tot_years is not None else 'N/A'} yrs vs JD {approved_jd.total_experience}."
            conf = "High" if tot_years is not None else "Low"
            method_label = "Total Experience Tenure Evaluator"
        elif strat == "education_credentials":
            ratio = _safe_ratio(edu_ratio)
            match_ev = [
                " ".join(p for p in (e.degree, e.specialization, e.institution) if p)
                for e in extracted_resume.education
            ][:5]
            if not match_ev:
                missing_weak = ["No formal education entries extracted from resume."]
            jd_reqs = list(approved_jd.qualifications[:4])
            explanation = edu_summary
            conf = "High" if match_ev else "Low"
            method_label = "Education & Qualification Alignment Evaluator"
        elif strat == "semantic_alignment":
            ratio = _safe_ratio(sem_ratio)
            match_ev = [f"Semantic method: {sem_method} ({round(ratio * 100.0, 1)}%)"]
            explanation = f"Semantic similarity ({sem_method}): {round(ratio * 100.0, 1)}%."
            method_label = "Semantic & Contextual Similarity Engine"
        elif strat == "projects_execution":
            ratio = _safe_ratio(proj_ratio)
            match_ev = [f"Project: {p.project_name} ({', '.join(p.technologies_used)})" for p in extracted_resume.projects[:5]] + list(proj_matches[:3])
            if not match_ev:
                missing_weak = ["No matching project or responsibility evidence detected."]
            jd_reqs = list(approved_jd.responsibilities[:5])
            explanation = f"Matched {len(proj_matches)}/{max(len(approved_jd.responsibilities), 1)} responsibility area(s)."
            conf = "High" if extracted_resume.projects else "Medium"
            method_label = "Project & Responsibility Execution Evaluator"
        elif strat == "certifications_compliance":
            ratio = _safe_ratio(cert_ratio)
            match_ev = list(extracted_resume.certifications[:6]) + list(extracted_resume.achievements[:3])
            explanation = cert_summary
            conf = "High" if match_ev else "Medium"
            method_label = "Certifications, Compliance & Achievements Evaluator"
        elif strat == "internships":
            intern_list = list(extracted_resume.internships) + [
                f"{w.job_title} at {w.company_name or 'Organization'}"
                for w in extracted_resume.work_experience
                if w.job_title and "intern" in w.job_title.lower()
            ]
            if intern_list:
                ratio = min(1.0, 0.70 + 0.15 * len(intern_list))
                match_ev = intern_list[:5]
                explanation = f"Found {len(intern_list)} internship/trainee entry(ies)."
            elif (extracted_resume.total_experience or 0.0) >= 2.0:
                ratio = 0.75
                match_ev = [f"Full-time tenure: {extracted_resume.total_experience} yrs"]
                explanation = "Experienced candidate; full-time professional tenure present."
            else:
                ratio = 0.20
                missing_weak = ["No internship or trainee entries found."]
                explanation = "No internship entries found in candidate resume."
            method_label = "Internship & Trainee Evidence Evaluator"
        elif strat == "soft_leadership":
            ratio, match_ev, jd_reqs, missing_weak, explanation, conf = _evaluate_cue_category(
                cat.category_name,
                (
                    "leadership",
                    "led",
                    "mentored",
                    "mentor",
                    "managed",
                    "supervised",
                    "owned",
                    "ownership",
                    "decision",
                    "stakeholder",
                    "cross-functional",
                    "architect",
                    "team lead",
                ),
                approved_jd,
                extracted_resume,
                baseline_when_empty_jd=0.15,
            )
            method_label = "Leadership & Ownership Evidence Evaluator"
        elif strat == "soft_communication":
            ratio, match_ev, jd_reqs, missing_weak, explanation, conf = _evaluate_cue_category(
                cat.category_name,
                (
                    "communication",
                    "presentation",
                    "presented",
                    "documentation",
                    "documented",
                    "client",
                    "stakeholder",
                    "collaborat",
                    "teamwork",
                    "report",
                    "written",
                    "verbal",
                    "interpersonal",
                ),
                approved_jd,
                extracted_resume,
                baseline_when_empty_jd=0.15,
            )
            method_label = "Communication & Collaboration Evidence Evaluator"
        elif strat == "problem_solving":
            ratio, match_ev, jd_reqs, missing_weak, explanation, conf = _evaluate_cue_category(
                cat.category_name,
                (
                    "problem solving",
                    "analytical",
                    "debug",
                    "debugging",
                    "troubleshoot",
                    "root cause",
                    "optimized",
                    "optimize",
                    "reduced latency",
                    "algorithm",
                    "solved",
                    "design",
                    "benchmark",
                ),
                approved_jd,
                extracted_resume,
                baseline_when_empty_jd=0.15,
            )
            method_label = "Problem Solving & Analytical Evidence Evaluator"
        elif strat == "research_experience":
            ratio, match_ev, jd_reqs, missing_weak, explanation, conf = _evaluate_cue_category(
                cat.category_name,
                (
                    "research",
                    "published",
                    "publication",
                    "paper",
                    "thesis",
                    "experiment",
                    "ablation",
                    "prototype",
                    "novel",
                    "r&d",
                    "ieee",
                    "arxiv",
                    "m.tech",
                    "ph.d",
                    "master",
                ),
                approved_jd,
                extracted_resume,
                baseline_when_empty_jd=0.10,
            )
            method_label = "Research & Experimentation Evidence Evaluator"
        elif strat == "project_management":
            ratio, match_ev, jd_reqs, missing_weak, explanation, conf = _evaluate_cue_category(
                cat.category_name,
                (
                    "project management",
                    "agile",
                    "scrum",
                    "sprint",
                    "kanban",
                    "roadmap",
                    "milestone",
                    "timeline",
                    "budget",
                    "coordinated",
                    "planning",
                    "jira",
                    "primavera",
                    "deliverable",
                ),
                approved_jd,
                extracted_resume,
                baseline_when_empty_jd=0.15,
            )
            method_label = "Project Management & Delivery Evaluator"
        elif strat == "domain_knowledge":
            ratio, match_ev, jd_reqs, missing_weak, explanation, conf = _evaluate_domain_knowledge_criterion(
                cat.category_name, approved_jd, extracted_resume, skill_details, skill_ratio, proj_ratio
            )
            method_label = f"Domain Knowledge Criterion Evaluator ({cat.category_name})"
        else:
            ratio, match_ev, jd_reqs, missing_weak, explanation, conf = custom_eval_map.get(
                cat.category_name,
                (0.0, [], jd_reqs, ["Custom evaluation unavailable."], "Insufficient evidence.", "Low"),
            )
            method_label = f"Hybrid Gemini + Evidence Evaluator ({spec.interpretation_source})"

        cat_score_100 = round(_safe_ratio(ratio) * 100.0, 2)
        weighted = round((cat_score_100 * cat.weight) / 100.0, 2)
        category_scores.append(
            DynamicCategoryScore(
                category_name=cat.category_name,
                normalized_name=spec.normalized_name,
                weight_percentage=cat.weight,
                raw_ratio=round(_safe_ratio(ratio), 4),
                category_score=cat_score_100,
                weighted_score=weighted,
                max_score=cat.weight,
                evaluation_method=method_label,
                category_interpretation=spec.competency_meaning,
                matching_evidence=match_ev,
                relevant_jd_requirements=[str(r) for r in jd_reqs if r],
                missing_or_weak_evidence=[str(m) for m in missing_weak if m],
                explanation=explanation,
                confidence_level=conf,  # type: ignore[arg-type]
            )
        )
        family_totals[strat] = round(family_totals.get(strat, 0.0) + weighted, 2)
        formula_parts.append(f"{cat.category_name} ({cat_score_100}% x {cat.weight}% = {weighted}/{cat.weight})")

    final_score = round(min(100.0, max(0.0, sum(c.weighted_score for c in category_scores))), 2)
    formula = f"Final ({final_score}) = " + " + ".join(formula_parts)

    return ComponentScoreBreakdown(
        technical_skills_score=family_totals.get("skills_coverage", 0.0)
        + family_totals.get("mandatory_skills", 0.0)
        + family_totals.get("preferred_skills", 0.0),
        experience_score=family_totals.get("experience_depth", 0.0)
        + family_totals.get("relevant_experience", 0.0)
        + family_totals.get("total_experience", 0.0),
        education_score=family_totals.get("education_credentials", 0.0),
        semantic_similarity_score=family_totals.get("semantic_alignment", 0.0),
        projects_and_responsibilities_score=family_totals.get("projects_execution", 0.0)
        + family_totals.get("project_management", 0.0),
        certifications_and_additional_score=family_totals.get("certifications_compliance", 0.0),
        category_scores=category_scores,
        final_match_score=final_score,
        weights_used=weights,
        formula_description=formula,
        scoring_notes=notes,
    )


def calculate_component_scores(
    skill_ratio: float,
    experience_ratio: float,
    education_ratio: float,
    semantic_ratio: float,
    projects_ratio: float,
    weights: ScoringWeights,
    notes: list[str],
    certifications_ratio: float = 0.0,
) -> ComponentScoreBreakdown:
    """Compute final match score deterministically using Python weighted arithmetic."""
    s_ratio = _safe_ratio(skill_ratio)
    ex_ratio = _safe_ratio(experience_ratio)
    ed_ratio = _safe_ratio(education_ratio)
    sm_ratio = _safe_ratio(semantic_ratio)
    pr_ratio = _safe_ratio(projects_ratio)
    cert_ratio = _safe_ratio(certifications_ratio)

    tech_score = round(s_ratio * weights.technical_skills, 2)
    exp_score = round(ex_ratio * weights.experience, 2)
    edu_score = round(ed_ratio * weights.education, 2)
    sem_score = round(sm_ratio * weights.semantic_similarity, 2)
    proj_score = round(pr_ratio * weights.projects_and_responsibilities, 2)
    cert_score = round(cert_ratio * weights.certifications_and_additional, 2)

    final_score = round(
        min(
            100.0,
            max(0.0, tech_score + exp_score + edu_score + sem_score + proj_score + cert_score),
        ),
        2,
    )

    legacy_cats = [
        DynamicCategoryScore(
            category_name=label,
            weight_percentage=wt,
            raw_ratio=round(rt, 4),
            weighted_score=sc,
            evaluation_method="Deterministic Python Evaluator",
            explanation="",
        )
        for label, wt, rt, sc in (
            ("Technical Skills", weights.technical_skills, s_ratio, tech_score),
            ("Experience", weights.experience, ex_ratio, exp_score),
            ("Education", weights.education, ed_ratio, edu_score),
            ("Semantic Similarity", weights.semantic_similarity, sm_ratio, sem_score),
            ("Projects & Responsibilities", weights.projects_and_responsibilities, pr_ratio, proj_score),
            ("Certifications & Additional", weights.certifications_and_additional, cert_ratio, cert_score),
        )
        if wt > 0
    ]

    formula = (
        f"Final ({final_score}) = Technical ({tech_score}/{weights.technical_skills}) + "
        f"Experience ({exp_score}/{weights.experience}) + "
        f"Education ({edu_score}/{weights.education}) + "
        f"Semantic ({sem_score}/{weights.semantic_similarity}) + "
        f"Projects/Responsibilities ({proj_score}/{weights.projects_and_responsibilities}) + "
        f"Certifications/Additional ({cert_score}/{weights.certifications_and_additional})"
    )

    return ComponentScoreBreakdown(
        technical_skills_score=tech_score,
        experience_score=exp_score,
        education_score=edu_score,
        semantic_similarity_score=sem_score,
        projects_and_responsibilities_score=proj_score,
        certifications_and_additional_score=cert_score,
        category_scores=legacy_cats,
        final_match_score=final_score,
        weights_used=weights,
        formula_description=formula,
        scoring_notes=notes,
    )


def rank_batch_candidates(
    batch: BatchSessionRecord,
    candidate_records: dict[str, CandidateSessionRecord],
) -> tuple[list[CandidateSummaryItem], list[CandidateSummaryItem], list[CandidateSummaryItem]]:
    """Rank completed/needs_review candidates descending by score; isolate failed and pending items."""
    completed_tuples: list[tuple[float, int, float, str, str, CandidateSummaryItem]] = []
    failed_items: list[CandidateSummaryItem] = []
    pending_items: list[CandidateSummaryItem] = []

    for job in batch.jobs:
        record = candidate_records.get(job.candidate_id)
        extracted = record.extracted_resume if record else None
        report = record.evaluation_report if record else None
        matching = record.matching_analysis if record else None
        decision = record.hr_decision if record else None

        base_item = CandidateSummaryItem(
            rank=None,
            candidate_id=job.candidate_id,
            job_id=job.job_id,
            filename=job.filename,
            candidate_name=extracted.candidate_name if extracted else None,
            email=extracted.email if extracted else None,
            match_score=report.overall_matching_score if report else None,
            category_scores=list(report.component_scores.category_scores) if report else [],
            matching_skills=list(report.matching_skills) if report else [],
            missing_skills=list(report.missing_skills) if report else [],
            ai_recommendation=report.ai_recommendation if report else None,
            processing_status=job.status,
            hr_decision=decision,
            error_message=job.error_message,
        )

        if job.status in ("completed", "needs_review") and report is not None:
            matched_mandatory_cnt = len(matching.matched_mandatory_skills) if matching else 0
            tot_exp = (extracted.total_experience or 0.0) if extracted else 0.0
            completed_tuples.append(
                (
                    report.overall_matching_score,
                    matched_mandatory_cnt,
                    tot_exp,
                    job.filename.lower(),
                    job.candidate_id,
                    base_item,
                )
            )
        elif job.status in ("failed", "extraction_failed"):
            failed_items.append(base_item)
        else:
            pending_items.append(base_item)

    completed_tuples.sort(key=lambda t: (-t[0], -t[1], -t[2], t[3], t[4]))

    ranked: list[CandidateSummaryItem] = []
    prev_score: float | None = None
    current_rank = 0
    for idx, (score, _, _, _, _, item) in enumerate(completed_tuples, start=1):
        if prev_score is None or score < prev_score:
            current_rank = idx
            prev_score = score
        item.rank = current_rank
        ranked.append(item)

    try:
        from services.jd_generation.jd_generator import emit_trace_stage

        emit_trace_stage(
            stage="Module 2: Candidate Ranking",
            operation_name="rank_batch_candidates",
            ai_api_used=False,
            result_source="PYTHON_LOCAL",
            context_ids={"batch_id": batch.batch_id, "flow_id": batch.batch_id},
            input_info={
                "batch_id": batch.batch_id,
                "total_jobs": len(batch.jobs),
                "jd_title": batch.approved_jd.job_title,
            },
            execution_info={"api_operation": "python_deterministic_ranking"},
            python_processing={
                "source_file": "backend/services/resume_processing/candidate_scoring_service.py",
                "function_name": "rank_batch_candidates",
                "operations_performed": [
                    "Sort completed/needs_review candidates descending by final_match_score",
                    "Tie-break by matched_mandatory_cnt desc, total_experience desc, filename asc",
                    "Assign standard competition ranks (ties share same rank)",
                ],
                "final_processed_output": {
                    "ranked_count": len(ranked),
                    "failed_count": len(failed_items),
                    "pending_count": len(pending_items),
                },
            },
            final_result={
                "ranked_count": len(ranked),
                "failed_count": len(failed_items),
                "pending_count": len(pending_items),
                "top_candidates": [
                    {
                        "rank": c.rank,
                        "candidate_id": c.candidate_id,
                        "match_score": c.match_score,
                        "ai_recommendation": c.ai_recommendation,
                    }
                    for c in ranked[:5]
                ],
                "next_stage": "Module 2: HR Shortlisting (Human-in-the-Loop Decision)",
            },
        )
    except Exception:
        pass

    return ranked, failed_items, pending_items

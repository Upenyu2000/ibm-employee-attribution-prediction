from __future__ import annotations

import random
import threading
import urllib.request
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

APP_NAME = "PeoplePulse Attrition Intelligence"
DATA_FILE = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-HR-Employee-Attrition.csv"
DATA_URLS = [
    "https://raw.githubusercontent.com/mragpavank/ibm-hr-analytics-attrition-dataset/master/WA_Fn-UseC_-HR-Employee-Attrition.csv",
    "https://cdn.jsdelivr.net/gh/mragpavank/ibm-hr-analytics-attrition-dataset@master/WA_Fn-UseC_-HR-Employee-Attrition.csv",
]
PALETTES = [
    ("Violet Pulse", "#7c3aed", "#111827", "#f8fafc", "#ede9fe"),
    ("Ocean Blue", "#0284c7", "#0f172a", "#f8fafc", "#e0f2fe"),
    ("Sunset Orange", "#ea580c", "#1c1917", "#fff7ed", "#ffedd5"),
    ("Emerald Night", "#059669", "#0f172a", "#ecfdf5", "#d1fae5"),
    ("Rose Quartz", "#e11d48", "#18181b", "#fff1f2", "#ffe4e6"),
    ("Electric Cyan", "#0891b2", "#0f172a", "#ecfeff", "#cffafe"),
]

MODEL_FEATURES = [
    "Age", "BusinessTravel", "Department", "DistanceFromHome", "Education",
    "EnvironmentSatisfaction", "Gender", "JobInvolvement", "JobLevel",
    "JobRole", "JobSatisfaction", "MaritalStatus", "MonthlyIncome",
    "NumCompaniesWorked", "OverTime", "PercentSalaryHike",
    "RelationshipSatisfaction", "StockOptionLevel", "TotalWorkingYears",
    "TrainingTimesLastYear", "WorkLifeBalance", "YearsAtCompany",
    "YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager",
]


def download_dataset(destination: Path = DATA_FILE) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    for url in DATA_URLS:
        try:
            with urllib.request.urlopen(url, timeout=45) as response:
                payload = response.read()
            destination.write_bytes(payload)
            frame = pd.read_csv(destination, encoding="utf-8-sig")
            if frame.shape != (1470, 35) or set(frame["Attrition"].unique()) != {"Yes", "No"}:
                raise ValueError(f"Unexpected dataset shape or target values: {frame.shape}")
            return destination
        except Exception as exc:  # pragma: no cover - network dependent
            last_error = exc
            destination.unlink(missing_ok=True)
    raise RuntimeError(f"Unable to download IBM dataset: {last_error}")


def build_model(frame: pd.DataFrame):
    usable = frame.dropna(subset=["Attrition"]).copy()
    X = usable[MODEL_FEATURES]
    y = usable["Attrition"].map({"No": 0, "Yes": 1})
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = [column for column in X.columns if column not in numeric]
    preprocessor = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), numeric),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
    ])
    model = Pipeline([
        ("prepare", preprocessor),
        ("classifier", LogisticRegression(max_iter=1500, class_weight="balanced", random_state=42)),
    ])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    metrics = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1": f1_score(y_test, predictions, zero_division=0),
        "ROC AUC": roc_auc_score(y_test, probabilities),
    }
    return model, metrics


class PeoplePulseApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title(APP_NAME)
        self.geometry("1280x820")
        self.minsize(1050, 700)
        self.palette = random.choice(PALETTES)
        self.frame = pd.DataFrame()
        self.filtered = pd.DataFrame()
        self.model = None
        self.metrics: dict[str, float] = {}
        self.inputs: dict[str, tk.Variable] = {}
        self._configure_style()
        self._build_ui()
        self.after(100, self.load_default_dataset)

    def _configure_style(self) -> None:
        name, accent, dark, light, soft = self.palette
        self.configure(bg=light)
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TFrame", background=light)
        style.configure("Card.TFrame", background="white", relief="flat")
        style.configure("TLabel", background=light, foreground=dark, font=("Segoe UI", 10))
        style.configure("Title.TLabel", background=light, foreground=dark, font=("Segoe UI Semibold", 22))
        style.configure("Subtitle.TLabel", background=light, foreground="#475569", font=("Segoe UI", 10))
        style.configure("CardTitle.TLabel", background="white", foreground="#64748b", font=("Segoe UI", 9))
        style.configure("CardValue.TLabel", background="white", foreground=accent, font=("Segoe UI Semibold", 20))
        style.configure("Accent.TButton", background=accent, foreground="white", padding=(14, 8), font=("Segoe UI Semibold", 10))
        style.map("Accent.TButton", background=[("active", accent)])
        style.configure("TNotebook", background=light, borderwidth=0)
        style.configure("TNotebook.Tab", padding=(16, 9), font=("Segoe UI Semibold", 10))
        style.map("TNotebook.Tab", background=[("selected", soft)], foreground=[("selected", dark)])
        style.configure("Treeview", rowheight=27, font=("Segoe UI", 9), fieldbackground="white")
        style.configure("Treeview.Heading", font=("Segoe UI Semibold", 9))
        self.accent, self.dark, self.light, self.soft = accent, dark, light, soft
        self.theme_name = name

    def _build_ui(self) -> None:
        header = ttk.Frame(self, padding=(24, 18))
        header.pack(fill="x")
        ttk.Label(header, text=APP_NAME, style="Title.TLabel").pack(side="left")
        right = ttk.Frame(header)
        right.pack(side="right")
        self.status = ttk.Label(right, text=f"Theme: {self.theme_name}", style="Subtitle.TLabel")
        self.status.pack(side="left", padx=(0, 12))
        ttk.Button(right, text="Import CSV", command=self.import_csv).pack(side="left", padx=4)
        ttk.Button(right, text="Download IBM Data", style="Accent.TButton", command=self.download_in_background).pack(side="left", padx=4)

        self.tabs = ttk.Notebook(self)
        self.tabs.pack(fill="both", expand=True, padx=24, pady=(0, 20))
        self.dashboard_tab = ttk.Frame(self.tabs, padding=16)
        self.explorer_tab = ttk.Frame(self.tabs, padding=16)
        self.predict_tab = ttk.Frame(self.tabs, padding=16)
        self.model_tab = ttk.Frame(self.tabs, padding=16)
        self.tabs.add(self.dashboard_tab, text="Executive Dashboard")
        self.tabs.add(self.explorer_tab, text="Workforce Explorer")
        self.tabs.add(self.predict_tab, text="Risk Prediction")
        self.tabs.add(self.model_tab, text="Model Performance")
        self._build_dashboard()
        self._build_explorer()
        self._build_predictor()
        self._build_model_tab()

    def _card(self, parent, title: str, column: int):
        card = ttk.Frame(parent, style="Card.TFrame", padding=18)
        card.grid(row=0, column=column, sticky="nsew", padx=7)
        parent.columnconfigure(column, weight=1)
        ttk.Label(card, text=title, style="CardTitle.TLabel").pack(anchor="w")
        value = ttk.Label(card, text="—", style="CardValue.TLabel")
        value.pack(anchor="w", pady=(8, 0))
        return value

    def _build_dashboard(self) -> None:
        cards = ttk.Frame(self.dashboard_tab)
        cards.pack(fill="x")
        self.kpi_people = self._card(cards, "EMPLOYEES", 0)
        self.kpi_attrition = self._card(cards, "ATTRITION RATE", 1)
        self.kpi_overtime = self._card(cards, "OVERTIME RATE", 2)
        self.kpi_income = self._card(cards, "AVERAGE MONTHLY INCOME", 3)
        body = ttk.Frame(self.dashboard_tab)
        body.pack(fill="both", expand=True, pady=(18, 0))
        left = ttk.Frame(body, style="Card.TFrame", padding=18)
        left.pack(side="left", fill="both", expand=True, padx=(0, 8))
        right = ttk.Frame(body, style="Card.TFrame", padding=18)
        right.pack(side="left", fill="both", expand=True, padx=(8, 0))
        ttk.Label(left, text="Attrition by department", style="CardTitle.TLabel").pack(anchor="w")
        self.department_text = tk.Text(left, height=18, bd=0, font=("Consolas", 10), bg="white", fg=self.dark)
        self.department_text.pack(fill="both", expand=True, pady=(12, 0))
        ttk.Label(right, text="Key retention signals", style="CardTitle.TLabel").pack(anchor="w")
        self.insight_text = tk.Text(right, height=18, bd=0, wrap="word", font=("Segoe UI", 11), bg="white", fg=self.dark)
        self.insight_text.pack(fill="both", expand=True, pady=(12, 0))

    def _build_explorer(self) -> None:
        filters = ttk.Frame(self.explorer_tab)
        filters.pack(fill="x", pady=(0, 12))
        self.department_filter = tk.StringVar(value="All")
        self.overtime_filter = tk.StringVar(value="All")
        ttk.Label(filters, text="Department").pack(side="left")
        self.department_combo = ttk.Combobox(filters, textvariable=self.department_filter, state="readonly", width=28)
        self.department_combo.pack(side="left", padx=(8, 18))
        ttk.Label(filters, text="Overtime").pack(side="left")
        self.overtime_combo = ttk.Combobox(filters, textvariable=self.overtime_filter, values=["All", "Yes", "No"], state="readonly", width=12)
        self.overtime_combo.pack(side="left", padx=(8, 18))
        ttk.Button(filters, text="Apply filters", style="Accent.TButton", command=self.apply_filters).pack(side="left")
        ttk.Button(filters, text="Export filtered CSV", command=self.export_filtered).pack(side="left", padx=8)
        columns = ["EmployeeNumber", "Age", "Department", "JobRole", "MonthlyIncome", "OverTime", "Attrition"]
        self.tree = ttk.Treeview(self.explorer_tab, columns=columns, show="headings")
        for column in columns:
            self.tree.heading(column, text=column)
            self.tree.column(column, width=145, anchor="center")
        self.tree.pack(fill="both", expand=True)

    def _build_predictor(self) -> None:
        outer = ttk.Frame(self.predict_tab)
        outer.pack(fill="both", expand=True)
        form = ttk.Frame(outer, style="Card.TFrame", padding=18)
        form.pack(side="left", fill="y", padx=(0, 10))
        result = ttk.Frame(outer, style="Card.TFrame", padding=22)
        result.pack(side="left", fill="both", expand=True, padx=(10, 0))
        fields = [
            ("Age", "number", 35), ("Department", "choice", ["Research & Development", "Sales", "Human Resources"]),
            ("JobRole", "choice", ["Research Scientist", "Laboratory Technician", "Sales Executive", "Sales Representative", "Manager", "Healthcare Representative", "Manufacturing Director", "Research Director", "Human Resources"]),
            ("MonthlyIncome", "number", 5000), ("DistanceFromHome", "number", 8),
            ("OverTime", "choice", ["No", "Yes"]), ("BusinessTravel", "choice", ["Travel_Rarely", "Travel_Frequently", "Non-Travel"]),
            ("JobSatisfaction", "number", 3), ("EnvironmentSatisfaction", "number", 3),
            ("WorkLifeBalance", "number", 3), ("YearsAtCompany", "number", 5),
            ("YearsWithCurrManager", "number", 3), ("StockOptionLevel", "number", 1),
        ]
        for row, (name, kind, default) in enumerate(fields):
            ttk.Label(form, text=name).grid(row=row, column=0, sticky="w", pady=5)
            if kind == "choice":
                variable = tk.StringVar(value=default[0])
                widget = ttk.Combobox(form, textvariable=variable, values=default, state="readonly", width=28)
            else:
                variable = tk.DoubleVar(value=default)
                widget = ttk.Entry(form, textvariable=variable, width=30)
            widget.grid(row=row, column=1, padx=(10, 0), pady=5)
            self.inputs[name] = variable
        ttk.Button(form, text="Calculate attrition risk", style="Accent.TButton", command=self.predict_risk).grid(row=len(fields), column=0, columnspan=2, sticky="ew", pady=(16, 0))
        ttk.Label(result, text="Predicted attrition risk", style="CardTitle.TLabel").pack(anchor="w")
        self.risk_value = ttk.Label(result, text="—", style="CardValue.TLabel")
        self.risk_value.pack(anchor="w", pady=(10, 14))
        self.risk_bar = ttk.Progressbar(result, maximum=100, length=430)
        self.risk_bar.pack(fill="x")
        self.risk_explanation = tk.Text(result, bd=0, wrap="word", font=("Segoe UI", 11), bg="white", fg=self.dark)
        self.risk_explanation.pack(fill="both", expand=True, pady=(18, 0))

    def _build_model_tab(self) -> None:
        self.metrics_text = tk.Text(self.model_tab, bd=0, font=("Consolas", 12), bg="white", fg=self.dark, padx=20, pady=20)
        self.metrics_text.pack(fill="both", expand=True)

    def load_default_dataset(self) -> None:
        if DATA_FILE.exists():
            self.load_frame(pd.read_csv(DATA_FILE, encoding="utf-8-sig"), str(DATA_FILE))
        else:
            self.status.configure(text="Dataset missing — use Download IBM Data")

    def load_frame(self, frame: pd.DataFrame, source: str) -> None:
        required = {"Attrition", "Department", "JobRole", "OverTime", "MonthlyIncome"}
        if not required.issubset(frame.columns):
            raise ValueError(f"Dataset is missing required columns: {sorted(required - set(frame.columns))}")
        self.frame = frame.copy()
        self.filtered = self.frame.copy()
        self.model, self.metrics = build_model(self.frame)
        self.status.configure(text=f"{len(self.frame):,} records • {Path(source).name} • Theme: {self.theme_name}")
        self.refresh_dashboard()
        departments = ["All"] + sorted(self.frame["Department"].dropna().astype(str).unique().tolist())
        self.department_combo.configure(values=departments)
        self.department_filter.set("All")
        self.apply_filters()
        self.refresh_metrics()

    def refresh_dashboard(self) -> None:
        attrition_rate = self.frame["Attrition"].eq("Yes").mean()
        overtime_rate = self.frame["OverTime"].eq("Yes").mean()
        self.kpi_people.configure(text=f"{len(self.frame):,}")
        self.kpi_attrition.configure(text=f"{attrition_rate:.1%}")
        self.kpi_overtime.configure(text=f"{overtime_rate:.1%}")
        self.kpi_income.configure(text=f"£{self.frame['MonthlyIncome'].mean():,.0f}")
        grouped = self.frame.groupby("Department")["Attrition"].apply(lambda s: s.eq("Yes").mean()).sort_values(ascending=False)
        lines = [f"{name:<28} {rate:>6.1%}" for name, rate in grouped.items()]
        self.department_text.delete("1.0", "end")
        self.department_text.insert("end", "\n".join(lines))
        overtime_yes = self.frame.loc[self.frame["OverTime"].eq("Yes"), "Attrition"].eq("Yes").mean()
        overtime_no = self.frame.loc[self.frame["OverTime"].eq("No"), "Attrition"].eq("Yes").mean()
        single = self.frame.loc[self.frame["MaritalStatus"].eq("Single"), "Attrition"].eq("Yes").mean()
        insights = (
            f"• Employees working overtime have an attrition rate of {overtime_yes:.1%}, compared with {overtime_no:.1%} without overtime.\n\n"
            f"• The highest departmental attrition rate is {grouped.index[0]} at {grouped.iloc[0]:.1%}.\n\n"
            f"• Single employees have an observed attrition rate of {single:.1%}.\n\n"
            "• Use these patterns for supportive workforce planning only. They do not prove why an individual may leave."
        )
        self.insight_text.delete("1.0", "end")
        self.insight_text.insert("end", insights)

    def apply_filters(self) -> None:
        if self.frame.empty:
            return
        result = self.frame.copy()
        if self.department_filter.get() != "All":
            result = result[result["Department"].eq(self.department_filter.get())]
        if self.overtime_filter.get() != "All":
            result = result[result["OverTime"].eq(self.overtime_filter.get())]
        self.filtered = result
        self.tree.delete(*self.tree.get_children())
        columns = self.tree["columns"]
        for _, row in result.head(1000).iterrows():
            self.tree.insert("", "end", values=[row.get(column, "") for column in columns])

    def _prediction_row(self) -> pd.DataFrame:
        if self.frame.empty:
            raise RuntimeError("Load the IBM dataset first")
        row = self.frame[MODEL_FEATURES].median(numeric_only=True).to_dict()
        for column in MODEL_FEATURES:
            if column not in row:
                modes = self.frame[column].mode(dropna=True)
                row[column] = modes.iloc[0] if not modes.empty else "Unknown"
        for name, variable in self.inputs.items():
            row[name] = variable.get()
        return pd.DataFrame([row], columns=MODEL_FEATURES)

    def predict_risk(self) -> None:
        try:
            row = self._prediction_row()
            probability = float(self.model.predict_proba(row)[0, 1])
            self.risk_value.configure(text=f"{probability:.1%}")
            self.risk_bar["value"] = probability * 100
            band = "High" if probability >= 0.65 else "Moderate" if probability >= 0.35 else "Lower"
            actions = []
            if row.iloc[0]["OverTime"] == "Yes":
                actions.append("Review workload and recurring overtime with the employee.")
            if float(row.iloc[0]["JobSatisfaction"]) <= 2:
                actions.append("Use a supportive career and job-satisfaction conversation.")
            if float(row.iloc[0]["WorkLifeBalance"]) <= 2:
                actions.append("Discuss flexible working or workload adjustments.")
            if float(row.iloc[0]["YearsSinceLastPromotion"]) >= 4:
                actions.append("Review development and progression opportunities.")
            if not actions:
                actions.append("Continue regular check-ins and monitor team-level patterns.")
            explanation = f"Risk band: {band}\n\n" + "\n".join(f"• {item}" for item in actions)
            explanation += "\n\nThis is an analytical decision-support signal, not evidence that the employee intends to leave."
            self.risk_explanation.delete("1.0", "end")
            self.risk_explanation.insert("end", explanation)
        except Exception as exc:
            messagebox.showerror(APP_NAME, str(exc))

    def refresh_metrics(self) -> None:
        self.metrics_text.delete("1.0", "end")
        lines = ["HOLD-OUT MODEL PERFORMANCE", "=" * 38, ""]
        lines.extend(f"{name:<12}: {value:.3f}" for name, value in self.metrics.items())
        lines += [
            "", "MODEL DESIGN", "=" * 38,
            "Class-weighted logistic regression",
            "25% stratified hold-out test set",
            "Median imputation and scaling for numeric fields",
            "Mode imputation and one-hot encoding for categorical fields",
            "", "RESPONSIBLE USE",
            "The model must not be used for adverse employment action.",
            "Predictions require human review, fairness testing and legal oversight.",
        ]
        self.metrics_text.insert("end", "\n".join(lines))

    def import_csv(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
        if path:
            try:
                self.load_frame(pd.read_csv(path, encoding="utf-8-sig"), path)
            except Exception as exc:
                messagebox.showerror(APP_NAME, str(exc))

    def export_filtered(self) -> None:
        if self.filtered.empty:
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV files", "*.csv")])
        if path:
            self.filtered.to_csv(path, index=False)
            messagebox.showinfo(APP_NAME, f"Exported {len(self.filtered):,} rows")

    def download_in_background(self) -> None:
        self.status.configure(text="Downloading and validating IBM dataset…")
        def worker():
            try:
                path = download_dataset()
                frame = pd.read_csv(path, encoding="utf-8-sig")
                self.after(0, lambda: self.load_frame(frame, str(path)))
            except Exception as exc:
                self.after(0, lambda: messagebox.showerror(APP_NAME, str(exc)))
        threading.Thread(target=worker, daemon=True).start()


if __name__ == "__main__":
    PeoplePulseApp().mainloop()

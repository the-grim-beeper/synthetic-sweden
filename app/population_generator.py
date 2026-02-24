"""
Synthetic Population Generator for Sweden

Uses Iterative Proportional Fitting (IPF) and weighted sampling to generate
synthetic individuals matching SCB demographic distributions.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from collections import defaultdict
import json
import hashlib


@dataclass
class DemographicAttribute:
    """Definition of a demographic attribute for synthetic population"""
    name: str
    categories: List[str]
    category_labels: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        if not self.category_labels:
            self.category_labels = {cat: cat for cat in self.categories}


@dataclass
class SyntheticPerson:
    """A synthetic individual with demographic attributes"""
    id: str
    attributes: Dict[str, str]
    weight: float = 1.0

    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            **self.attributes,
            "weight": self.weight
        }

    def describe(self) -> str:
        parts = []
        for key, value in self.attributes.items():
            parts.append(f"{key}: {value}")
        return ", ".join(parts)


class MarginalDistribution:
    def __init__(self, attributes: List[str], counts: pd.DataFrame):
        self.attributes = attributes
        self.counts = counts
        self.total = counts['count'].sum()

    @property
    def proportions(self) -> pd.DataFrame:
        df = self.counts.copy()
        df['proportion'] = df['count'] / self.total
        return df


class SyntheticPopulationGenerator:
    """Generates synthetic population using Iterative Proportional Fitting"""

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.attributes: Dict[str, DemographicAttribute] = {}
        self.marginals: List[MarginalDistribution] = []
        self.joint_distribution: Optional[pd.DataFrame] = None

    def add_attribute(self, attribute: DemographicAttribute):
        self.attributes[attribute.name] = attribute

    def add_marginal(self, marginal: MarginalDistribution):
        for attr in marginal.attributes:
            if attr not in self.attributes:
                raise ValueError(f"Unknown attribute: {attr}")
        self.marginals.append(marginal)

    def _initialize_joint(self) -> pd.DataFrame:
        from itertools import product

        all_categories = {
            name: attr.categories
            for name, attr in self.attributes.items()
        }

        attr_names = list(all_categories.keys())
        combinations = list(product(*[all_categories[name] for name in attr_names]))

        df = pd.DataFrame(combinations, columns=attr_names)
        df['count'] = 1.0

        return df

    def fit_ipf(self, max_iterations: int = 100, tolerance: float = 1e-6) -> pd.DataFrame:
        joint = self._initialize_joint()
        target_total = self.marginals[0].total if self.marginals else len(joint)

        for iteration in range(max_iterations):
            max_diff = 0.0

            for marginal in self.marginals:
                group_cols = marginal.attributes
                grouped = joint.groupby(group_cols)['count'].sum().reset_index()
                grouped.columns = list(group_cols) + ['current_count']

                target = marginal.counts.copy()
                target.columns = list(group_cols) + ['target_count']

                merged = grouped.merge(target, on=list(group_cols), how='left')
                merged['target_count'] = merged['target_count'].fillna(0)

                merged['factor'] = np.where(
                    merged['current_count'] > 0,
                    merged['target_count'] / merged['current_count'],
                    0
                )

                joint = joint.merge(
                    merged[list(group_cols) + ['factor']],
                    on=list(group_cols),
                    how='left'
                )
                joint['count'] = joint['count'] * joint['factor'].fillna(1)
                joint = joint.drop(columns=['factor'])

                diff = np.abs(merged['target_count'] - merged['current_count']).max()
                max_diff = max(max_diff, diff)

            if max_diff < tolerance:
                break

        joint['count'] = joint['count'] * (target_total / joint['count'].sum())
        self.joint_distribution = joint
        return joint

    def sample(self, n: int, with_replacement: bool = True) -> List[SyntheticPerson]:
        if self.joint_distribution is None:
            raise ValueError("Must call fit_ipf() first")

        joint = self.joint_distribution
        probs = joint['count'].values / joint['count'].sum()

        indices = self.rng.choice(
            len(joint),
            size=n,
            replace=with_replacement,
            p=probs
        )

        persons = []
        attr_cols = [col for col in joint.columns if col != 'count']

        for i, idx in enumerate(indices):
            row = joint.iloc[idx]
            attributes = {col: str(row[col]) for col in attr_cols}

            person_id = hashlib.md5(
                f"{i}_{json.dumps(attributes, sort_keys=True)}_{self.seed}".encode()
            ).hexdigest()[:12]

            persons.append(SyntheticPerson(
                id=person_id,
                attributes=attributes,
                weight=1.0
            ))

        return persons

    def to_dataframe(self, persons: List[SyntheticPerson]) -> pd.DataFrame:
        return pd.DataFrame([p.to_dict() for p in persons])


class FocusPanelBuilder:
    def __init__(self, population: List[SyntheticPerson]):
        self.population = population
        self.df = pd.DataFrame([p.to_dict() for p in population])

    def stratified_sample(
        self,
        n: int,
        strata: Dict[str, List[str]],
        seed: int = 42
    ) -> List[SyntheticPerson]:
        rng = np.random.default_rng(seed)

        mask = pd.Series([True] * len(self.df))
        for attr, values in strata.items():
            mask &= self.df[attr].isin(values)

        eligible = self.df[mask]

        if len(eligible) < n:
            n = len(eligible)

        selected_indices = rng.choice(eligible.index, size=n, replace=False)
        selected_ids = set(self.df.loc[selected_indices, 'id'])
        return [p for p in self.population if p.id in selected_ids]

    def quota_sample(
        self,
        n: int,
        quotas: Dict[str, Dict[str, float]],
        seed: int = 42
    ) -> List[SyntheticPerson]:
        rng = np.random.default_rng(seed)
        selected = []

        for attr, value_props in quotas.items():
            for value, prop in value_props.items():
                target_n = int(n * prop)

                selected_ids = {p.id for p in selected}
                eligible = [
                    p for p in self.population
                    if p.id not in selected_ids and p.attributes.get(attr) == value
                ]

                if len(eligible) < target_n:
                    target_n = len(eligible)

                if target_n > 0:
                    indices = rng.choice(len(eligible), size=target_n, replace=False)
                    selected.extend([eligible[i] for i in indices])

        return selected[:n]

    def to_llm_context(
        self,
        persons: List[SyntheticPerson],
        include_weights: bool = False
    ) -> str:
        lines = [f"Focus panel of {len(persons)} synthetic Swedish respondents:\n"]

        for i, person in enumerate(persons, 1):
            desc = person.describe()
            if include_weights:
                desc += f", weight: {person.weight:.3f}"
            lines.append(f"Respondent {i}: {desc}")

        return "\n".join(lines)


def build_sweden_population_simple() -> SyntheticPopulationGenerator:
    gen = SyntheticPopulationGenerator(seed=42)

    gen.add_attribute(DemographicAttribute(
        name="age_group",
        categories=["18-29", "30-44", "45-64", "65+"],
        category_labels={
            "18-29": "18-29 years",
            "30-44": "30-44 years",
            "45-64": "45-64 years",
            "65+": "65 years and older"
        }
    ))

    gen.add_attribute(DemographicAttribute(
        name="sex",
        categories=["M", "F"],
        category_labels={"M": "Male", "F": "Female"}
    ))

    gen.add_attribute(DemographicAttribute(
        name="education",
        categories=["compulsory", "secondary", "post_secondary"],
        category_labels={
            "compulsory": "Compulsory education (9 years)",
            "secondary": "Upper secondary education",
            "post_secondary": "Post-secondary education"
        }
    ))

    gen.add_attribute(DemographicAttribute(
        name="region_type",
        categories=["metro", "urban", "rural"],
        category_labels={
            "metro": "Metropolitan area (Stockholm, Gothenburg, Malm\u00f6)",
            "urban": "Other urban area",
            "rural": "Rural area"
        }
    ))

    gen.add_attribute(DemographicAttribute(
        name="employment",
        categories=["employed", "unemployed", "student", "retired", "other"],
        category_labels={
            "employed": "Employed",
            "unemployed": "Unemployed",
            "student": "Student",
            "retired": "Retired",
            "other": "Other (parental leave, disability, etc.)"
        }
    ))

    gen.add_attribute(DemographicAttribute(
        name="income_quintile",
        categories=["Q1", "Q2", "Q3", "Q4", "Q5"],
        category_labels={
            "Q1": "Lowest 20%",
            "Q2": "20-40%",
            "Q3": "40-60%",
            "Q4": "60-80%",
            "Q5": "Highest 20%"
        }
    ))

    gen.add_marginal(MarginalDistribution(
        attributes=["age_group", "sex"],
        counts=pd.DataFrame([
            {"age_group": "18-29", "sex": "M", "count": 720000},
            {"age_group": "18-29", "sex": "F", "count": 680000},
            {"age_group": "30-44", "sex": "M", "count": 1050000},
            {"age_group": "30-44", "sex": "F", "count": 1000000},
            {"age_group": "45-64", "sex": "M", "count": 1250000},
            {"age_group": "45-64", "sex": "F", "count": 1240000},
            {"age_group": "65+", "sex": "M", "count": 980000},
            {"age_group": "65+", "sex": "F", "count": 1100000},
        ])
    ))

    gen.add_marginal(MarginalDistribution(
        attributes=["education"],
        counts=pd.DataFrame([
            {"education": "compulsory", "count": 850000},
            {"education": "secondary", "count": 3600000},
            {"education": "post_secondary", "count": 3570000},
        ])
    ))

    gen.add_marginal(MarginalDistribution(
        attributes=["region_type"],
        counts=pd.DataFrame([
            {"region_type": "metro", "count": 3400000},
            {"region_type": "urban", "count": 3100000},
            {"region_type": "rural", "count": 1520000},
        ])
    ))

    gen.add_marginal(MarginalDistribution(
        attributes=["employment"],
        counts=pd.DataFrame([
            {"employment": "employed", "count": 4850000},
            {"employment": "unemployed", "count": 400000},
            {"employment": "student", "count": 650000},
            {"employment": "retired", "count": 2020000},
            {"employment": "other", "count": 100000},
        ])
    ))

    gen.add_marginal(MarginalDistribution(
        attributes=["income_quintile"],
        counts=pd.DataFrame([
            {"income_quintile": "Q1", "count": 1604000},
            {"income_quintile": "Q2", "count": 1604000},
            {"income_quintile": "Q3", "count": 1604000},
            {"income_quintile": "Q4", "count": 1604000},
            {"income_quintile": "Q5", "count": 1604000},
        ])
    ))

    gen.fit_ipf(max_iterations=100)

    return gen

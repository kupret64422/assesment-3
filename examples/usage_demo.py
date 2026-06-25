"""Quick usage demo for the example modules.

Run this file to see simple outputs showing Visual Structure, Encapsulation,
and Modularity examples.
"""

from visual_structure import VisualReport, Section
from encapsulation import StudentRecord
from modularity import FeatureModule, Pipeline


def demo_visual():
    r = VisualReport("Course Report")
    s1 = Section("Overview", ["Top performer: Liam", "Dataset size: 21"])
    s2 = Section("Metrics")
    s2.add("Level1 RMSE: 4.488")
    r.add_section(s1)
    r.add_section(s2)
    print(r.render())


def demo_encapsulation():
    s = StudentRecord("Liam", {"Maths_Advanced": 98})
    s.set_grade("Physics", 98)
    print(s)
    print("Grades (safe copy):", s.grades)
    print("Average:", s.average())


def demo_modularity():
    p = Pipeline()
    p.add_module(FeatureModule("scale", lambda x: x / 100))
    p.add_module(FeatureModule("offset", lambda x: x + 0.5))
    print("Pipeline result for 98:", p.run(98))


if __name__ == "__main__":
    print("--- Visual Structure Demo ---")
    demo_visual()
    print("\n--- Encapsulation Demo ---")
    demo_encapsulation()
    print("\n--- Modularity Demo ---")
    demo_modularity()

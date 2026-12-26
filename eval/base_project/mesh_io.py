"""Read the bracket mesh and attach the FEA results to it as point arrays."""
import csv
import os

import vtk

CASES = ("ver", "hor", "dia", "tor")


def data_path(name):
    folder = os.environ.get("BRACKET_DATA_DIR")
    if not folder:
        folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
    path = os.path.join(folder, name)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path} is missing; run eval/fetch_data.py to download it")
    return path


def read_mesh():
    reader = vtk.vtkUnstructuredGridReader()
    reader.SetFileName(data_path("148.vtk"))
    reader.Update()
    return reader.GetOutput()


def new_array(name, kind=vtk.vtkDoubleArray, components=1):
    array = kind()
    array.SetName(name)
    array.SetNumberOfComponents(components)
    return array


def attach_results(grid):
    """Add surf and, for each load case, <case>_stress, <case>_magdisp, <case>_disp."""
    surf = new_array("surf", vtk.vtkIntArray)
    arrays = [surf]
    stress, magdisp, disp = {}, {}, {}
    for case in CASES:
        stress[case] = new_array(case + "_stress")
        magdisp[case] = new_array(case + "_magdisp")
        disp[case] = new_array(case + "_disp", components=3)
        arrays += [stress[case], magdisp[case], disp[case]]
    with open(data_path("148field.csv"), newline="") as handle:
        for row in csv.DictReader(handle):
            surf.InsertNextValue(int(row["surf"]))
            for case in CASES:
                stress[case].InsertNextValue(float(row[case + "_stress"]))
                magdisp[case].InsertNextValue(float(row[case + "_magdisp"]))
                disp[case].InsertNextTuple3(*(float(row[f"{case}_{axis}disp"]) for axis in "xyz"))
    if surf.GetNumberOfTuples() != grid.GetNumberOfPoints():
        raise ValueError("the results file and the mesh have different node counts")
    for array in arrays:
        grid.GetPointData().AddArray(array)
    return grid


def load_bracket():
    return attach_results(read_mesh())

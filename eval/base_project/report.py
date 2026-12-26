"""Numbers that describe the mesh and its result arrays."""
import math

import vtk


def mesh_summary(grid):
    box = grid.GetBounds()
    types = vtk.vtkCellTypes()
    grid.GetDistinctCellTypes(types)
    names = [vtk.vtkCellTypeUtilities.GetClassNameFromTypeId(types.GetCellType(i))
             for i in range(types.GetNumberOfTypes())]
    return {
        "nodes": grid.GetNumberOfPoints(),
        "elements": grid.GetNumberOfCells(),
        "cell_types": sorted(names),
        "size": [box[2 * i + 1] - box[2 * i] for i in range(3)],
        "volume": total_volume(grid),
    }


def total_volume(grid):
    sizes = vtk.vtkCellSizeFilter()
    sizes.SetInputData(grid)
    sizes.ComputeSumOn()
    sizes.Update()
    return sizes.GetOutput().GetFieldData().GetArray("Volume").GetValue(0)


def volume_range(grid):
    sizes = vtk.vtkCellSizeFilter()
    sizes.SetInputData(grid)
    sizes.Update()
    return sizes.GetOutput().GetCellData().GetArray("Volume").GetRange()


def aspect_ratio_range(grid):
    quality = vtk.vtkCellQuality()
    quality.SetInputData(grid)
    quality.SetQualityMeasureToAspectRatio()
    quality.Update()
    return quality.GetOutput().GetCellData().GetArray("CellQuality").GetRange()


def field_range(grid, name):
    """Smallest and largest value of a point array (vector length for 3 components)."""
    array = grid.GetPointData().GetArray(name)
    return array.GetRange(0 if array.GetNumberOfComponents() == 1 else -1)


def node_of_max(grid, name):
    """(node number, value) of the largest value of a point array."""
    array = grid.GetPointData().GetArray(name)
    values = [math.sqrt(sum(v * v for v in array.GetTuple(i))) if array.GetNumberOfComponents() > 1
              else array.GetValue(i) for i in range(array.GetNumberOfTuples())]
    node = max(range(len(values)), key=values.__getitem__)
    return node, values[node]

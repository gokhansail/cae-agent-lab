"""Surface view of a mesh with element edges and nodes. python view.py opens the bracket."""
import vtk

from mesh_io import load_bracket


def numbered_surface(grid):
    """Outer faces; arrays node_id and element_id keep the original numbers."""
    ids = vtk.vtkGenerateIds()
    ids.SetInputData(grid)
    ids.PointIdsOn()
    ids.CellIdsOn()
    ids.SetPointIdsArrayName("node_id")
    ids.SetCellIdsArrayName("element_id")
    surface = vtk.vtkDataSetSurfaceFilter()
    surface.SetInputConnection(ids.GetOutputPort())
    surface.Update()
    return surface.GetOutput()


def element_nodes(grid, element):
    ids = grid.GetCell(element).GetPointIds()
    return [ids.GetId(i) for i in range(ids.GetNumberOfIds())]


def locate(grid, surface, face, position):
    """Element behind a surface face, its nodes and the node nearest to position."""
    element = int(surface.GetCellData().GetArray("element_id").GetValue(face))
    nodes = element_nodes(grid, element)
    nearest = min(nodes, key=lambda n: vtk.vtkMath.Distance2BetweenPoints(grid.GetPoint(n), position))
    return {"element": element, "nodes": nodes, "nearest_node": nearest}


def make_actor(data, color, point_size=None):
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(data)
    mapper.ScalarVisibilityOff()
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(*color)
    if point_size:
        actor.GetProperty().SetPointSize(point_size)
    return actor


def show(grid):
    """Window. Keys: n nodes on/off, g edges on/off, p report the element under the mouse."""
    surface = numbered_surface(grid)
    body = make_actor(surface, (0.8, 0.82, 0.86))
    body.GetProperty().EdgeVisibilityOn()
    dots = vtk.vtkVertexGlyphFilter()
    dots.SetInputData(surface)
    dots.Update()
    nodes = make_actor(dots.GetOutput(), (0.85, 0.2, 0.15), 3)
    nodes.VisibilityOff()
    label = vtk.vtkTextActor()
    label.SetPosition(10, 10)
    label.GetTextProperty().SetColor(0, 0, 0)
    renderer = vtk.vtkRenderer()
    for prop in (body, nodes, label):
        renderer.AddViewProp(prop)
    renderer.SetBackground(1, 1, 1)
    window = vtk.vtkRenderWindow()
    window.AddRenderer(renderer)
    window.SetSize(1000, 700)
    interactor = vtk.vtkRenderWindowInteractor()
    interactor.SetRenderWindow(window)
    picker = vtk.vtkCellPicker()
    picker.PickFromListOn()
    picker.AddPickList(body)

    def on_key(caller, _event):
        key = caller.GetKeySym()
        if key == "n":
            nodes.SetVisibility(not nodes.GetVisibility())
        elif key == "g":
            body.GetProperty().SetEdgeVisibility(not body.GetProperty().GetEdgeVisibility())
        elif key == "p":
            x, y = caller.GetEventPosition()
            if picker.Pick(x, y, 0, renderer):
                found = locate(grid, surface, picker.GetCellId(), picker.GetPickPosition())
                label.SetInput(f"element {found['element']}, nodes {found['nodes']}, nearest {found['nearest_node']}")
            else:
                label.SetInput("nothing here")
        window.Render()

    interactor.AddObserver("KeyPressEvent", on_key)
    renderer.ResetCamera()
    window.Render()
    interactor.Start()


if __name__ == "__main__":
    show(load_bracket())

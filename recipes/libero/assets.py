"""Compile a lighter MJCF solely in a dedicated, non-rendering process."""

from contextlib import contextmanager
from xml.etree import ElementTree as ET


def physics_xml(xml):
    """Retain named geoms and all collision meshes. Never change inertial inputs."""
    root = ET.fromstring(xml)
    compiler = root.find("compiler")
    asset = root.find("asset")
    if (
        root.tag != "mujoco"
        or asset is None
        or compiler is None
        or compiler.get("inertiagrouprange", "").split() != ["0", "0"]
        or any(
            root.find(".//" + tag) is not None
            for tag in ("default", "include", "plugin", "flex", "skin", "layer")
        )
    ):
        raise ValueError("Expected the expanded rigid LIBERO scene with inertia from group zero")

    # Textures have no effect on rigid dynamics. Keep material names and indices.
    for material in asset.findall("material"):
        material.attrib.pop("texture", None)
    for tex in asset.findall("texture"):
        asset.remove(tex)

    # robosuite builds name-to-ID maps for visual geoms even when cameras are off.
    # Preserve each named slot. Only replace explicit non-colliders excluded from
    # inertial compilation and not referenced by any contact, sensor or other node.
    references = {value for node in root.iter() for key, value in node.attrib.items() if key != "name"}
    removed = set()
    for geom in root.iter("geom"):
        mesh = geom.get("mesh")
        if (
            mesh
            and geom.get("type") == "mesh"
            and geom.get("group") == "1"
            and geom.get("contype") == geom.get("conaffinity") == "0"
            and geom.get("name")
            and geom.get("name") not in references
        ):
            removed.add(geom.attrib.pop("mesh"))
            geom.set("type", "sphere")
            geom.set("size", "0.001")
    removed.difference_update(item.get("mesh") for item in root.iter() if item.get("mesh"))
    for mesh in asset.findall("mesh"):
        if mesh.get("name") in removed:
            asset.remove(mesh)
    return ET.tostring(root, encoding="unicode")


@contextmanager
def physics_assets(enabled):
    """Intercept only the constructor inside one dedicated environment process."""
    if not enabled:
        yield
        return
    from robosuite.utils.binding_utils import MjSim

    original = vars(MjSim)["from_xml_string"]
    if not isinstance(original, classmethod):
        raise ValueError("Unknown robosuite model loader")

    def load(cls, xml):
        return original.__func__(cls, physics_xml(xml))

    MjSim.from_xml_string = classmethod(load)
    try:
        yield
    finally:
        MjSim.from_xml_string = original

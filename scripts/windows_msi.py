"""Local per-user Windows Installer package with a removable .dscraft Open verb."""

from contextlib import chdir
from pathlib import Path
import os
from tempfile import TemporaryDirectory
import uuid

import msilib as m
from msilib import schema, sequence


NAMESPACE = uuid.UUID("cc64ef2c-b65d-44cf-9e94-cd9f95e51551")


def guid(text):
    return "{" + str(uuid.uuid5(NAMESPACE, text)).upper() + "}"


def setup_dialog(db):
    m.add_data(db, "TextStyle", [("Studio", "Segoe UI", 10, None, 0)])
    m.add_data(db, "Property", [("DefaultUIFont", "Studio")])
    dialog = m.Dialog(db, "Welcome", 50, 50, 326, 145, 3, "[ProductName] [ProductVersion]",
                      "Install", "Install", "Back")
    dialog.text("Intro", 12, 14, 302, 82, 3,
                "Install DeepSkyCraft for your Windows account?\r\n\r\n"
                "Adds a Start menu shortcut and support for opening .dscraft project files. "
                "Original photos and projects are stored separately.")
    dialog.pushbutton("Install", 164, 110, 72, 21, 3, "Install", "Back").event("EndDialog", "Return")
    dialog.pushbutton("Back", 244, 110, 70, 21, 3, "Cancel", "Install").event("EndDialog", "Exit")
    m.add_data(db, "InstallUISequence", [("Welcome", "NOT Installed", 1250)])
    m.add_data(db, "InstallUISequence", [row for row in sequence.InstallUISequence if row[2] > 0])


def write_installer(folder: Path, files: list[str], version: str, cache: Path,
                    *, destination: Path | None = None):
    """Cabinet inputs are exactly the previously verified delivery manifest."""
    installer = destination.resolve() if destination else folder.parent / f"DeepSkyCraft-{version}-x64.msi"
    if installer.exists():
        raise FileExistsError(installer)
    cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache) as tmp, chdir(folder):
        temp_path = Path(tmp) / installer.name
        db = m.init_database(str(temp_path), schema, "DeepSkyCraft", guid("product/" + version),
                             version, "DeepSkyCraft")
        info = db.GetSummaryInformation(2)
        info.SetProperty(m.PID_WORDCOUNT, 10)  # compressed, no elevated privileges
        info.SetProperty(m.PID_PAGECOUNT, 500)
        info.Persist()
        del info
        m.add_data(db, "Property", [("INSTALLLEVEL", "1"), ("ARPNOMODIFY", "1"),
                                    ("UpgradeCode", guid("upgrade")), ("SecureCustomProperties", "OLDSTUDIO")])
        m.add_data(db, "Upgrade", [(guid("upgrade"), None, version, None, 1, None, "OLDSTUDIO")])
        m.add_data(db, "InstallExecuteSequence", sequence.InstallExecuteSequence)
        setup_dialog(db)
        m.add_data(db, "Directory", [
            ("TARGETDIR", None, "SourceDir"), ("LocalAppDataFolder", "TARGETDIR", "."),
            ("ProgramMenuFolder", "TARGETDIR", "."), ("Apps", "LocalAppDataFolder", "Programs"),
            ("INSTALLDIR", "Apps", "DSCRAFT|DeepSkyCraft")])
        m.Feature(db, "Studio", "DeepSkyCraft", "Desktop studio", 1, directory="INSTALLDIR")
        dirs = {Path(): "INSTALLDIR"}
        components = {}
        regbase = r"Software\DeepSkyCraft\Components"
        for n, directory in enumerate(sorted({Path(name).parent for name in files})):
            parent = Path()
            for part in directory.parts:
                child = parent / part
                if child not in dirs:
                    code = "D%d" % len(dirs)
                    m.add_data(db, "Directory", [(code, dirs[parent], code + "|" + part)])
                    dirs[child] = code
                parent = child
            comp, key = f"C{n}", f"R{n}"
            components[directory] = comp
            component_id = guid(directory.as_posix())
            m.add_data(db, "Component", [(comp, component_id, dirs[directory], 260, None, key)])
            m.add_data(db, "FeatureComponents", [("Studio", comp)])
            m.add_data(db, "Registry", [(key, 1, regbase, component_id, version, comp)])
        entries = []
        for i, name in enumerate(files, start=1):
            file = Path(name)
            code = f"F{i}"
            m.add_data(db, "File", [(code, components[file.parent], code + "|" + file.name,
                                      file.stat().st_size, None, None, 512, i)])
            entries.append((str(file), code))
        root = components[Path()]
        progid = r"Software\Classes\DeepSkyCraft.Project"
        extension = r"Software\Classes\.dscraft"
        # Never take over a .dscraft association that the user already set.
        m.add_data(db, "Component", [("DefaultType", guid("project-extension"), "INSTALLDIR",
                                     260 | 128, None, "ProjectType")])
        m.add_data(db, "FeatureComponents", [("Studio", "DefaultType")])
        m.add_data(db, "Registry", [
            ("ProjectName", 1, progid, None, "DeepSkyCraft project", root),
            ("ProjectIcon", 1, progid + r"\DefaultIcon", None, '"[INSTALLDIR]DeepSkyCraft.exe",0', root),
            ("OpenProject", 1, progid + r"\shell\open\command", None, '"[INSTALLDIR]DeepSkyCraft.exe" "%1"', root),
            ("ProjectType", 1, extension, None, "DeepSkyCraft.Project", "DefaultType"),
            ("OpenWith", 1, extension + r"\OpenWithProgids", "DeepSkyCraft.Project", "", root)])
        m.add_data(db, "Shortcut", [("StudioMenu", "ProgramMenuFolder", "DSCRAFT|DeepSkyCraft",
                                     root, "[INSTALLDIR]DeepSkyCraft.exe", None, "DeepSkyCraft",
                                     None, None, None, 1, "INSTALLDIR")])
        db.Commit()
        cab = Path(tmp) / "studio.cab"
        m.FCICreate(os.path.relpath(cab), entries)
        m.add_data(db, "Media", [(1, len(entries), None, "#studio.cab", None, None)])
        m.add_stream(db, "studio.cab", str(cab))
        db.Commit()
        db.Close()
        del db
        temp_path.rename(installer)
    print(installer, installer.stat().st_size)

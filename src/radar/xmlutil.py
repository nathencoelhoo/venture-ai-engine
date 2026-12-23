"""Small helpers for parsing XML from external services."""

import xml.etree.ElementTree as ET

from src.radar.models import CollectorError


def parse_xml(text: str) -> ET.Element:
    """Parse XML from an external service.

    Documents that declare a DTD or entities are rejected before parsing. Entity declarations
    are what "billion laughs" and external-entity attacks need, and neither arXiv Atom feeds nor
    SEC Form D filings legitimately use them.
    """
    head = text[:4096].upper()
    if "<!DOCTYPE" in head or "<!ENTITY" in text.upper():
        raise CollectorError("refusing to parse XML that declares a DTD or entities")
    try:
        return ET.fromstring(text)
    except ET.ParseError as error:
        raise CollectorError(f"malformed XML: {error}") from error


def local_name(tag: str) -> str:
    """Strip an XML namespace: ``{ns}entry`` becomes ``entry``."""
    return tag.rsplit("}", 1)[-1]


def find_text(root: ET.Element, name: str) -> str | None:
    """Text of the first element called ``name`` anywhere below ``root``, ignoring namespaces."""
    for element in root.iter():
        if local_name(element.tag) == name and element.text and element.text.strip():
            return element.text.strip()
    return None


def find_child_text(root: ET.Element, parent: str, child: str) -> str | None:
    """Text of ``child`` inside the first ``parent`` element, ignoring namespaces."""
    for element in root.iter():
        if local_name(element.tag) != parent:
            continue
        for sub in element.iter():
            if local_name(sub.tag) == child and sub.text and sub.text.strip():
                return sub.text.strip()
        return None
    return None

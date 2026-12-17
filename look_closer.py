"""Authors: Marc Chehwan, Joseph AbdelKarim"""
import sys

from seeing_dark.mistakes import look_closer
from seeing_dark.prepare import read_settings

settings = read_settings(sys.argv[1])
look_closer(settings)

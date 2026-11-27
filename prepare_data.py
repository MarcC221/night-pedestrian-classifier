"""Authors: Marc Chehwan, Joseph AbdelKarim"""
import sys

from seeing_dark.prepare import prepare_data, read_settings

settings = read_settings(sys.argv[1])
prepare_data(settings)

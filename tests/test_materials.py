"""核对演练输入的交换格式、张量关系和访问方式。"""
import unittest

import numpy as np
from inspect_materials import read_materials


class MaterialTests(unittest.TestCase):
    def setUp(self):
        self.data, self.arrays = read_materials()

    def test_arrays_are_read_only_mapped(self):
        self.assertTrue(self.arrays)
        self.assertTrue(all(isinstance(array, np.memmap) and not array.flags.writeable
                            for array in self.arrays.values()))

    def test_related_observations_are_present(self):
        before,after = self.data['generations'].values()
        self.assertNotEqual(before['rows']['lab:oxide'], after['rows']['lab:oxide'])
        self.assertNotEqual(before['aliases']['lab:ox'], after['aliases']['lab:ox'])
        loads = [event for event in self.data['events'] if event['op']=='load']
        self.assertNotEqual(loads[0]['page'],loads[0]['returned_page'])
        self.assertNotEqual(loads[2]['page'],loads[2]['returned_page'])
        self.assertEqual(before['originals']['origin_00']['rows'][:2], [0,3])
        self.assertGreater(self.arrays['origin_00'].nbytes,self.arrays['origin_01'].nbytes)
        malformed = next(event for event in loads if 'returned_tensor' in event)
        expected = after['originals'][malformed['page']]
        self.assertEqual(malformed['page'], malformed['returned_page'])
        self.assertNotEqual(malformed['returned_content_id'], expected['content_id'])
        self.assertFalse(np.array_equal(self.arrays['origin_changed'], self.arrays['origin_10']))
        self.assertGreater(self.arrays['rowbank'].nbytes,self.data['big_profile']['budget'])


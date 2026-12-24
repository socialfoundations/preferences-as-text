"""Tests of the entry points' helpers: llms_for_md.pipeline.commons."""
from argparse import ArgumentParser, Namespace
from unittest.mock import Mock, patch

from llms_for_md.pipeline.commons import KeyValueAction, get_results_file_prefix


class TestKeyValueAction:
    """Tests for KeyValueAction class."""

    def setup_method(self):
        """Set up test environment."""
        self.parser = ArgumentParser()
        self.action = KeyValueAction(
            option_strings=['--test-param'],
            dest='test_params'
        )

    def test_init(self):
        """Test initialization of KeyValueAction."""
        assert self.action.option_strings == ['--test-param']
        assert self.action.dest == 'test_params'
        assert self.action.nargs is None

    def test_call_simple_values(self):
        """Test KeyValueAction with simple values."""
        namespace = Namespace()

        # Integer
        self.action(self.parser, namespace, 'num=42', '--test-param')
        assert namespace.test_params == {'num': 42}

        # Float
        self.action(self.parser, namespace, 'pi=3.14', '--test-param')
        assert namespace.test_params == {'num': 42, 'pi': 3.14}

        # String
        self.action(self.parser, namespace, 'greeting=hello', '--test-param')
        assert namespace.test_params == {'num': 42, 'pi': 3.14, 'greeting': 'hello'}

        # Boolean
        self.action(self.parser, namespace, 'flag=True', '--test-param')
        assert namespace.test_params == {'num': 42, 'pi': 3.14, 'greeting': 'hello', 'flag': True}

    def test_call_complex_values(self):
        """Test KeyValueAction with complex values."""
        namespace = Namespace()

        # List
        self.action(self.parser, namespace, 'numbers=[1, 2, 3]', '--test-param')
        assert namespace.test_params == {'numbers': [1, 2, 3]}

        # Dictionary
        self.action(self.parser, namespace, 'config={"a": 1, "b": 2}', '--test-param')
        assert namespace.test_params == {'numbers': [1, 2, 3], 'config': {'a': 1, 'b': 2}}

    def test_call_nonliteral_values(self):
        """Test KeyValueAction with values that can't be parsed as literals."""
        namespace = Namespace()

        # Regular string without quotes
        self.action(self.parser, namespace, 'text=hello world', '--test-param')
        assert namespace.test_params == {'text': 'hello world'}

        # Invalid Python syntax
        self.action(self.parser, namespace, 'invalid={1:}', '--test-param')
        assert namespace.test_params == {'text': 'hello world', 'invalid': '{1:}'}

    def test_call_no_separator(self):
        """Test KeyValueAction with no separator."""
        namespace = Namespace()
        mock_parser = Mock()

        # Should raise an error
        self.action(mock_parser, namespace, 'invalid_format', '--test-param')
        mock_parser.error.assert_called_once()
        assert "expects KEY=VALUE" in mock_parser.error.call_args[0][0]

    def test_call_create_dict(self):
        """Test KeyValueAction when the dictionary doesn't exist yet."""
        namespace = Namespace()

        # First call creates the dict
        self.action(self.parser, namespace, 'first=1', '--test-param')
        assert namespace.test_params == {'first': 1}


class TestGetResultsFilePrefix:

    @patch('llms_for_md.pipeline.commons.datetime')
    def test_get_results_file_prefix(self, mock_datetime):
        """Test the file prefix generation."""
        # Mock datetime to return a fixed value
        mock_datetime.now.return_value.strftime.return_value = "2023-01-01_12-00-00"

        # Test with standard model name
        prefix = get_results_file_prefix("model1")
        assert prefix == "2023-01-01_12-00-00_model1"

        # Test with model name containing special characters
        prefix = get_results_file_prefix("model@with!special#chars")
        assert prefix == "2023-01-01_12-00-00_model_with_special_chars"

        # Verify datetime was called with correct format
        mock_datetime.now.return_value.strftime.assert_called_with("%Y-%m-%d_%H-%M-%S")
